import os
import re
import time

import chromadb
import fitz  # PyMuPDF
import streamlit as st
from google import genai
from google.genai import errors, types
import sys
from pathlib import Path
from dotenv import load_dotenv

BACKEND = Path(__file__).resolve().parent / "backend" / "horror-ai"

sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND.parent / "study-classifier"))
load_dotenv(BACKEND / ".env")

from study_classifier import classify
from summarizer import summarize_book

# reuse the helpers from ingest.py (keep ingest.py in the same folder)
from ingest import chunk_text, describe_page, has_visuals

TEXT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "")
MAX_CONTEXT_CHARS = 40000
MAX_UPLOAD_PAGES = 60
MAX_HISTORY_MESSAGES = 8  # how many earlier messages the AI remembers

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
db = chromadb.PersistentClient(path="db")
col = db.get_or_create_collection("books")

STRICT_RULES = (
    "You are a study assistant. Use ONLY the provided book excerpts. "
    "Cite every claim as (Book, p.N). If the excerpts do not contain the answer, "
    "reply exactly: Not covered in the provided books. "
    "Earlier messages show the conversation so far, so follow-up questions refer to them. "
    "Write formulas in LaTeX using $...$."
)

EXPLAIN_RULES = (
    "You are Lectra, a friendly study tutor who can answer any question. "
    "You are given excerpts from the student's course books. "
    "If the excerpts help, use them and cite the page as (Book, p.N). "
    "If they don't help, just answer from your general knowledge with no citations, "
    "and don't mention the excerpts or say the book doesn't cover it. "
    "Earlier messages show the conversation so far, so follow-up questions refer to them. "
    "Explain simply, assume the student may be confused, and give a small example "
    "when useful. "
    "Never invent page numbers and never claim the book says something it does not. "
    "Write formulas in LaTeX using $...$."
)


def llm(user, rules=STRICT_RULES, history=None):
    """history = list of (role, text) with role 'user' or 'model'."""
    contents = [
        types.Content(role=role, parts=[types.Part(text=text)])
        for role, text in (history or [])
    ]
    contents.append(types.Content(role="user", parts=[types.Part(text=user)]))
    for model in [TEXT_MODEL] + ([FALLBACK_MODEL] if FALLBACK_MODEL else []):
        for attempt in range(4):
            try:
                r = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(system_instruction=rules),
                )
                return r.text or "No response. Try again."
            except errors.APIError as e:
                if e.code in (429, 500, 503):  # busy or rate limited: wait and retry
                    time.sleep(2 * 2 ** attempt)
                else:
                    raise
    st.error("Gemini is busy or the free quota is used up. Wait a minute and try again.")
    st.stop()


OPTION = r"(?:\*\*)?\(?{}[.)](?:\*\*)?\s"
INLINE_OPTIONS = re.compile(
    r"^(.*?)\s*" + r"\s+".join(f"({OPTION.format(x)}.*?)" for x in "ABCD") + r"\s*$"
)
OPTION_LINE = re.compile(r"^\s*(?:[-*]\s+)?(" + OPTION.format("[A-D]") + r".*)$")


def format_quiz(text):
    key = re.search(r"^[#*\s]*answer key", text, re.IGNORECASE | re.MULTILINE)
    cut = key.start() if key else len(text)
    out = []
    for line in text[:cut].split("\n"):
        if re.fullmatch(r"\s*([-*_])\1{2,}\s*", line):
            continue
        inline = INLINE_OPTIONS.match(line)
        for part in inline.groups() if inline else [line]:
            option = OPTION_LINE.match(part)
            out.append(f"\n{option.group(1).strip()}\n" if option else part)
            if option and option.group(1).lstrip("*(").startswith("D"):
                out.append("\n---\n")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)) + text[cut:]


def teaching_chunks(items):
    useful = [i for i in items if not i[0].get("skip")]
    return [i for i in useful if i[0].get("study_types") != "question"] or useful or items


def get_pages(book, start, end):
    res = col.get(
        where={"$and": [{"book": book}, {"page": {"$gte": start}}, {"page": {"$lte": end}}]},
        include=["documents", "metadatas"],
    )
    items = sorted(zip(res["metadatas"], res["documents"]), key=lambda x: x[0]["page"])
    text = "\n\n".join(f"[{m['book']}, p.{m['page']}] {d}" for m, d in teaching_chunks(items))
    truncated = len(text) > MAX_CONTEXT_CHARS
    return text[:MAX_CONTEXT_CHARS], truncated


def ingest_pdf(data, book, start, end, use_vision, bar):
    doc = fitz.open(stream=data, filetype="pdf")
    end = min(end, len(doc))
    total = end - start + 1
    ids, docs, metas = [], [], []

    for n, p in enumerate(range(start, end + 1)):
        page = doc[p - 1]

        for i, c in enumerate(chunk_text(page.get_text())):
            ids.append(f"{book}-p{p}-t{i}")
            docs.append(c)

            analysis = classify(c)

            metas.append({
                "book": book,
                "page": p,
                "kind": "text",
                **analysis
            })

        if use_vision and has_visuals(page):
            try:
                d = describe_page(client, page)
            except Exception:
                d = "NONE"

            if d and d.upper() != "NONE":
                ids.append(f"{book}-p{p}-fig")
                docs.append("[Figure/formula description] " + d)
                metas.append({"book": book, "page": p, "kind": "figure"})

        bar.progress((n + 1) / total)

    if docs:
        col.delete(where={"$and": [
            {"book": book}, {"kind": "text"}, {"page": {"$gte": start}}, {"page": {"$lte": end}},
        ]})

    for i in range(0, len(docs), 100):
        col.upsert(
            ids=ids[i:i + 100],
            documents=docs[i:i + 100],
            metadatas=metas[i:i + 100]
        )

    doc.close()
    return len(docs)


def show_sources(sources):
    with st.expander("Sources retrieved"):
        for book_, page_, kind_, snippet, metadata in sources:
            st.markdown(f"**{book_}, p.{page_}** ({kind_})")
            st.caption(snippet)

            st.write("Study type:", metadata.get("study_types", "Unknown").replace("_", " "))

st.set_page_config(page_title="Lectra", layout="wide")
st.title("Lectra")
st.caption("Your course books, summarized, quizzed and explained, with page citations.")

# ---------- Sidebar: upload ----------
with st.sidebar:
    st.header("Add a book or notes")
    up = st.file_uploader("PDF file", type="pdf")
    if up:
        data = up.getvalue()
        n_pages = len(fitz.open(stream=data, filetype="pdf"))
        name = st.text_input("Book name (used in citations)", value=os.path.splitext(up.name)[0])
        st.caption(f"{n_pages} pages in this file")
        a = st.number_input("From page", 1, n_pages, 1)
        b = st.number_input("To page", 1, n_pages, n_pages)
        vis = st.checkbox("Also read figures and formulas (slower, uses quota)")
        if st.button("Add to Lectra"):
            if b < a:
                st.error("'To page' must be after 'From page'.")
            elif vis and b - a + 1 > MAX_UPLOAD_PAGES:
                st.error(f"Please add at most {MAX_UPLOAD_PAGES} pages at a time.")
            elif not name.strip():
                st.error("Give the book a name.")
            else:
                bar = st.progress(0)
                with st.spinner("Reading pages..."):
                    n = ingest_pdf(data, name.strip(), int(a), int(b), vis, bar)
                if n:
                    st.success(f"Added {n} chunks from '{name.strip()}'.")
                else:
                    st.warning("No text found. This PDF may be scanned images.")

all_meta = col.get(include=["metadatas"])["metadatas"]
books = sorted({m["book"] for m in all_meta})
if not books:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

tab_ask, tab_sum, tab_quiz = st.tabs(["Ask a question", "Summary", "Practice quiz"])

# ---------- Q&A (chat) ----------
with tab_ask:
    if "chat" not in st.session_state:
        st.session_state.chat = []
    chat = st.session_state.chat

    c1, c2, c3 = st.columns([2, 2, 1])
    strict = c1.toggle(
        "Course only",
        help="On: answers only from your uploaded material. "
             "Off: answers any question, using your material when it helps.",
    )
    scope = c2.selectbox(
        "Book", ["All books"] + books, key="ask_book", label_visibility="collapsed"
    )
    if c3.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()

    for msg in chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                show_sources(msg["sources"])

    q = st.chat_input("Ask a question, or follow up on the last answer")
    if q:
        with st.chat_message("user"):
            st.markdown(q)

        # search with the previous question too, so short follow-ups ("why?") still find the right pages
        prev = [m["content"] for m in chat if m["role"] == "user"][-1:]
        kw = {"query_texts": [" ".join(prev + [q])], "n_results": 10, "where": {"skip": {"$ne": True}}}
        if scope != "All books":
            kw["where"] = {"$and": [{"book": scope}, kw["where"]]}
        res = col.query(**kw)
        docs, metas = res["documents"][0], res["metadatas"][0]
        context = "\n\n".join(f"[{m['book']}, p.{m['page']}] {d}" for d, m in zip(docs, metas))
        rules = STRICT_RULES if strict else EXPLAIN_RULES
        history = [
            ("user" if m["role"] == "user" else "model", m["content"])
            for m in chat[-MAX_HISTORY_MESSAGES:]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = llm(f"Excerpts:\n{context}\n\nQuestion: {q}", rules, history)
            st.markdown(answer)
            sources = [ (m["book"], m["page"], m["kind"], d[:300], m)
    for d, m in zip(docs, metas)
]
            show_sources(sources)

        chat.append({"role": "user", "content": q})
        chat.append({"role": "assistant", "content": answer, "sources": sources})

    if chat:
        transcript = "\n\n".join(
            ("You: " if m["role"] == "user" else "Lectra: ") + m["content"] for m in chat
        )
        st.download_button("Download this chat", transcript, file_name="lectra_chat.txt")

# ---------- Summary ----------
with tab_sum:
    book = st.selectbox("Book", books, key="sum_book")

    c1, c2 = st.columns(2)

    start = c1.number_input(
        "From page", min_value=1, value=1, key="sum_a"
    )

    end = c2.number_input(
        "To page", min_value=1, value=15, key="sum_b"
    )

    if st.button("Summarize"):
        res = col.get(
            where={
                "$and": [
                    {"book": book},
                    {"page": {"$gte": int(start)}},
                    {"page": {"$lte": int(end)}}
                ]
            },
            include=["documents", "metadatas"]
        )

        items = sorted(
            zip(res["metadatas"], res["documents"]),
            key=lambda x: x[0]["page"]
        )

        chunks = [
            {
                "chunk_id": i + 1,
                "text": f"[{m['book']}, p.{m['page']}] {d}"
            }
            for i, (m, d) in enumerate(teaching_chunks(items))
        ]

        if not chunks:
            st.error("No content found in this page range.")
        else:
            with st.spinner("Summarizing book..."):
                summary = summarize_book(chunks, batch_size=120)

            st.markdown(summary)

# ---------- Quiz ----------
with tab_quiz:
    book = st.selectbox("Book", books, key="quiz_book")
    c1, c2, c3 = st.columns(3)
    pages = [m["page"] for m in all_meta if m["book"] == book]
    first, last = min(pages), max(pages)
    range_key = f"{book}_{first}_{last}"
    start = c1.number_input("From page", first, last, first, key=f"quiz_a_{range_key}")
    end = c2.number_input("To page", first, last, last, key=f"quiz_b_{range_key}")
    n = c3.slider("Questions", 3, 10, 5)
    if st.button("Generate quiz"):
        text, truncated = get_pages(book, int(start), int(end))
        if not text:
            st.error("No content stored for that page range.")
        else:
            if truncated:
                st.warning(
                    "That range is too long to use in full, so this quiz only covers the "
                    "first part of it. Pick a smaller range to cover later pages."
                )
            with st.spinner("Writing questions..."):
                out = llm(
                    f"Excerpts:\n{text}\n\nWrite {n} multiple-choice questions (options A-D) "
                    "that can be answered ONLY from these excerpts. "
                    "Put each option on its own line, starting with A., B., C. or D. "
                    "Put all questions first, "
                    "then an 'Answer key' section with the correct letter, a one-line "
                    "explanation, and the source (Book, p.N) for each."
                )
            st.markdown(format_quiz(out))
