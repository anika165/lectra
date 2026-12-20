from gemini_service import client
import json
import re


def keep_valid_citations(summary, chunks):
    pages = [int(n) for c in chunks for n in re.findall(r"^\[.*?, p\.(\d+)\]", c["text"])]
    if not pages:
        return summary

    def fix(match):
        kept = []
        for part in re.split(r"[,;]", match.group(1)):
            numbers = [int(n) for n in re.findall(r"\d+", part)]
            if numbers and all(min(pages) <= n <= max(pages) for n in numbers):
                kept.append(re.sub(r"\bpp?\.\s*", "", part).strip())
        return f" (p.{', '.join(kept)})" if kept else ""

    return re.sub(r"\s*\((pp?\.[^()]*)\)", fix, summary)


def summarize_batch(batch):
    context = "\n\n".join(
        chunk["text"]
        for chunk in batch
    )

    prompt = f"""
    Summarize the following section of course material for a student.

    Include, where the section covers them:
    - Main ideas
    - Key terms with short definitions
    - Important explanations, processes and formulas
    - Examples that make an idea clearer

    Keep the order of the material.
    Cite pages in the form (p.12). Take the number only from the [book, p.N] tag
    at the start of each passage. Ignore page numbers printed inside the passage,
    and never cite figure, section or equation numbers as pages.
    Leave out anything the section does not cover.
    Use only the text below. Do not invent information.

    Section:
    {context}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


def summarize_book(chunks, batch_size=60):
    summaries = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        print(f"Summarizing batch {i // batch_size + 1}...")

        summary = keep_valid_citations(summarize_batch(batch), batch)
        summaries.append(summary)

    combined = "\n\n".join(summaries)

    prompt = f"""
    Combine these section summaries, which are in order,
    into one clear study summary for a student.

    Use these headings, and skip any that have no content:
    - Overview (2 to 3 sentences)
    - Main ideas
    - Key terms
    - Important explanations and formulas
    - Helpful examples

    Merge repeated points.
    Keep the page citations in the form (p.12).
    Use only the summaries below. Do not invent information.

    Section summaries:
    {combined}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return keep_valid_citations(response.text, chunks)


if __name__ == "__main__":
    with open("data/analyzed_book.json",
              encoding="utf-8") as file:
        chunks = json.load(file)

    summary = summarize_book(chunks)

    print("\nFinal Book Summary:")
    print(summary)

    with open("data/book_summary.txt", "w",
              encoding="utf-8") as file:
        file.write(summary)

    print("\nSummary saved successfully!")