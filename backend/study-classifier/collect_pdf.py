import argparse
import random
import re
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pymupdf

from collect_data import (BASE_DIR, MERGED_LABELS, MIN_TRAIN_PURITY, chunk_text, download, most_rows,
                          openstax_modules, save)
from collect_more import PRETEXT_TEST, download_pretext, pretext_modules

TRAIN_PDFS = ["business-ethics", "introduction-sociology", "introductory-statistics-bundle",
              "college-physics-bundle", "introduction-business", "entrepreneurship"]
TEST_PDFS = ["principles-marketing", "principles-finance", "introduction-philosophy"]
NEW_TEST_PDFS = ["introduction-anthropology", "world-history", "ula"]
PRETEXT_BOOKS = {"ula": PRETEXT_TEST[0]}
PDF_SITE = "https://assets.openstax.org/oscms-prodcms/media/documents/"
PDF_NAMES = {
    "business-ethics": "business-ethics_-_WEB.pdf",
    "introduction-sociology": "introduction-sociology-3e_-_WEB.pdf",
    "introductory-statistics-bundle": "introductory-statistics-2e_-_WEB.pdf",
    "college-physics-bundle": "college-physics-2e_-_WEB.pdf",
    "introduction-business": "Introduction_to_Business_2e_-_WEB.pdf",
    "entrepreneurship": "Entrepreneurship-WEB.pdf",
    "principles-marketing": "principles-marketing_-_WEB.pdf",
    "principles-finance": "principles-finance_-_WEB.pdf",
    "introduction-philosophy": "Introduction_to_Philosophy-WEB.pdf",
    "introduction-anthropology": "IntroductiontoAnthropology-WEB.pdf",
    "world-history": "World_History_Volume_1-WEB.pdf",
    "ula": "https://understandinglinearalgebra.org/ula.pdf",
}
GRAM = 5
MIN_MATCHED = 0.3
MIN_CHARS = 80


def words(text):
    return re.findall(r"[a-z]{2,}", text.lower().replace("ﬁ", "fi").replace("ﬂ", "fl"))


def grams(text):
    found = words(text)
    return [" ".join(found[i:i + GRAM]) for i in range(len(found) - GRAM + 1)]


def source_index(book, sources):
    index = {}
    modules = (pretext_modules(PRETEXT_BOOKS[book], sources) if book in PRETEXT_BOOKS
               else openstax_modules(book, sources))
    for _, blocks in modules:
        for label, text in blocks:
            label = MERGED_LABELS.get(label, label)
            for gram in grams(text):
                index[gram] = label if index.get(gram, label) == label else None
    return index


def label_chunk(chunk, index):
    found = grams(chunk)
    votes = Counter(index[g] for g in found if index.get(g))
    matched = sum(votes.values())
    if not found or matched / len(found) < MIN_MATCHED:
        return None, 0
    label, count = votes.most_common(1)[0]
    return label, count / matched


def collect_pdf(book, pdf, sources, min_purity, splitter=chunk_text):
    index = source_index(book, sources)
    with pymupdf.open(pdf) as document:
        pages = [page.get_text() for page in document]
    labelled = [[(chunk, *label_chunk(chunk, index)) for chunk in splitter(page)] for page in pages]
    matched = [i for i, page in enumerate(labelled) if any(label for _, label, _ in page)]
    runs = [i for i in matched if i + 3 < len(pages) and sum(j in matched for j in range(i, i + 4)) == 4]
    first = runs[0]
    index_page = next((i for i in range(len(pages) * 9 // 10, len(pages))
                       if re.match(r"\s*index\b", pages[i], re.IGNORECASE)
                       and len(re.findall(r"\d\s*$", pages[i], re.MULTILINE)) > 30), len(pages))
    groups = {}
    for number, page in enumerate(labelled):
        for chunk, label, purity in page:
            if number < first or number >= index_page:
                label, purity = "not_useful", 1
            if label and purity >= min_purity and len(chunk) >= MIN_CHARS:
                kind = "front_or_index" if number < first or number >= index_page else label
                groups.setdefault(kind, []).append([book, f"pdf-{number + 1}", label, round(purity, 2), chunk])
    rows = []
    for kind in sorted(groups):
        random.Random(f"{book}-{kind}").shuffle(groups[kind])
        rows += groups[kind][:50 if kind == "front_or_index" else most_rows(kind)]
    return book, rows, {k: len(v) for k, v in groups.items()}, (first + 1, index_page + 1, len(pages))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, default=BASE_DIR / "sources")
    ap.add_argument("--pdfs", type=Path, default=BASE_DIR / "sources" / "pdf")
    args = ap.parse_args()
    args.pdfs.mkdir(parents=True, exist_ok=True)
    for book, name in PDF_NAMES.items():
        if book in PRETEXT_BOOKS:
            download_pretext(PRETEXT_BOOKS[book], args.sources)
        else:
            download(book, args.sources)
        if not (args.pdfs / f"{book}.pdf").exists():
            urllib.request.urlretrieve(name if name.startswith("http") else PDF_SITE + name, args.pdfs / f"{book}.pdf")
    for name, books, purity in (("train_pdf", TRAIN_PDFS, MIN_TRAIN_PURITY), ("test_pdf", TEST_PDFS, 0),
                                ("test_pdf_new", NEW_TEST_PDFS, 0)):
        rows = []
        with ProcessPoolExecutor(4) as pool:
            jobs = [pool.submit(collect_pdf, b, args.pdfs / f"{b}.pdf", args.sources, purity) for b in books]
            for job in jobs:
                book, book_rows, found, (first, index_page, pages) = job.result()
                rows += book_rows
                print(f"{book:32} content from page {first}, index from {index_page}, of {pages}: {found}")
        save(name, rows)


if __name__ == "__main__":
    main()
