import argparse
import os
import re

import chromadb
import fitz  # PyMuPDF
from google import genai
from google.genai import types

VISION_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

VISION_PROMPT = (
    "This is one page of a textbook. Describe every graph, diagram, image-table and "
    "formula on it so a student could study from your text alone. Write formulas in "
    "LaTeX. For graphs mention the axes, labels and trends. If the page has no "
    "figures or formulas, reply exactly: NONE"
)


MIN_CHUNK_CHARS = 250
SECTION_START = re.compile(
    r"^(\d[\d.]* )?(worked example|example|case study|definition|theorem|exercises?|problems|"
    r"(review|discussion|practice|self-check|critical thinking|conceptual|short answer)? ?questions|"
    r"check your understanding|key (terms|concepts|takeaways|equations)|glossary|(chapter |section )?summary|"
    r"(chapter|section) review|references|bibliography|endnotes|works cited|further reading|"
    r"suggested (reading|resource)s?|learning (objectives|outcomes)|link to learning)\b[^.?!]{0,70}$",
    re.IGNORECASE,
)
NUMBERED_LINE = re.compile(r"^\(?\d{1,3}[.)](\s|$)")


def chunk_text(text, max_chars=900):
    chunks, cur, numbered = [], "", False
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        starts_list = bool(NUMBERED_LINE.match(line)) and not numbered
        new_part = len(cur) >= MIN_CHUNK_CHARS and (starts_list or SECTION_START.match(line))
        if cur and (new_part or len(cur) + len(line) + 1 > max_chars):
            chunks.append(cur)
            cur, numbered = line, False
        else:
            cur = f"{cur} {line}".strip()
        numbered = numbered or bool(NUMBERED_LINE.match(line))
    if cur:
        chunks.append(cur)
    return chunks


def has_visuals(page):
    return len(page.get_images()) > 0 or len(page.get_drawings()) > 20


def describe_page(client, page):
    png = page.get_pixmap(dpi=130).tobytes("png")
    resp = client.models.generate_content(
        model=VISION_MODEL,
        contents=[types.Part.from_bytes(data=png, mime_type="image/png"), VISION_PROMPT],
    )
    return (resp.text or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--book", required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--vision", action="store_true")
    args = ap.parse_args()

    client = None
    if args.vision:
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    db = chromadb.PersistentClient(path="db")
    col = db.get_or_create_collection("books")

    doc = fitz.open(args.pdf)
    end = args.end or len(doc)
    ids, docs, metas = [], [], []

    for pdf_page in range(args.start, end + 1):
        page = doc[pdf_page - 1]
        shown = pdf_page - args.offset

        text = page.get_text()
        if len(text.strip()) < 30 and not args.vision:
            print(f"p.{shown}: almost no text (scanned page?) - skipping")
        for i, c in enumerate(chunk_text(text)):
            ids.append(f"{args.book}-p{shown}-t{i}")
            docs.append(c)
            metas.append({"book": args.book, "page": shown, "kind": "text"})

        if client and has_visuals(page):
            try:
                d = describe_page(client, page)
            except Exception as e:
                print(f"p.{shown}: vision failed ({e})")
                d = "NONE"
            if d and d.upper() != "NONE":
                ids.append(f"{args.book}-p{shown}-fig")
                docs.append("[Figure/formula description] " + d)
                metas.append({"book": args.book, "page": shown, "kind": "figure"})
                print(f"p.{shown}: figure/formula described")

    if not docs:
        print("Nothing to store. Check the page range, or the PDF may be scanned.")
        return

    for i in range(0, len(docs), 100):
        col.upsert(ids=ids[i:i + 100], documents=docs[i:i + 100], metadatas=metas[i:i + 100])
    print(f"Done. Stored {len(docs)} chunks from '{args.book}'.")


if __name__ == "__main__":
    main()