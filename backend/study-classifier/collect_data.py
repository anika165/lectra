import argparse
import csv
import random
import re
import subprocess
import sys
import textwrap
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lxml import etree

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parents[1]))

from ingest import chunk_text

TRAIN_BOOKS = [
    "biology-bundle", "anatomy-physiology", "american-government",
    "introduction-sociology", "introductory-statistics-bundle",
    "college-physics-bundle", "university-physics-bundle",
    "principles-economics-bundle", "business-ethics",
    "principles-accounting", "principles-data-science",
]
REPO_NAMES = {"principles-accounting": "principles-accounting-bundle"}
TEST_BOOKS = ["chemistry-bundle", "psychology", "astronomy"]

MAX_PER_BOOK_AND_LABEL = 150
MAX_EXPLANATIONS_PER_BOOK = 250
MERGED_LABELS = {"example": "explanation", "worked": "explanation"}
PAGE_CHARS = 3000
MIN_CHUNK_CHARS = 80
MIN_TRAIN_PURITY = 0.7

SECTION_LABELS = [
    (r"ap-connection|key-equations|formula-review", None),
    (r"summary|key-concepts", "explanation"),
    (r"reference|further|suggested-reading|contrib-auth|learning-objectives", "not_useful"),
    (r"review|exercise|question|quiz|practice|homework|critical-thinking|free-response|"
     r"multiple-choice|short-answer|problems|application|figuring|test-prep|activities", "question"),
]
NOTE_LABELS = [
    (r"work-it-out|are-you-ready|concept-check|write-philosopher|fieldwork-activity", "question"),
    (r"real-world|in-action|in-practice|marketing-practice|concepts-practice|companies-conscience|"
     r"managing-change|catching-spirit|expanding-around|ethical-considerations", None),
    (r"think-through|your-turn|marketing-dashboard", "worked"),
    (r"read-philosopher|think-philosopher", "explanation"),
    (r"os-teacher|delete-me", None),
    (r"reference|link-to-learning|linkup|objectives|get-connected|interactive|media|further", "not_useful"),
    (r"check-understanding|\btry\b", "question"),
]
SKIP_TAGS = {"figure", "media", "table", "title", "metadata", "label"}


def tag(element):
    return etree.QName(element).localname if isinstance(element.tag, str) else None


def text_of(element):
    parts = []

    def walk(node):
        name = tag(node)
        if name is not None and name not in SKIP_TAGS - {"title"}:
            if node.text:
                parts.append(node.text)
            for child in node:
                walk(child)
                if child.tail:
                    parts.append(child.tail)
            if name in {"title", "para", "item", "newline", "mtd"}:
                parts.append(" ")

    walk(element)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def match_label(class_name, rules, default):
    for pattern, label in rules:
        if re.search(pattern, class_name or ""):
            return label
    return default


def read_blocks(root):
    blocks = []
    counter = [0]

    def add(label, text):
        if text:
            blocks.append((label, text))

    def walk(node, label):
        for child in node:
            name = tag(child)
            if name is None or name in SKIP_TAGS:
                continue
            if name == "abstract":
                add("not_useful", text_of(child))
            elif name == "definition":
                term = " ".join(text_of(c) for c in child if tag(c) == "term")
                meaning = " ".join(text_of(c) for c in child if tag(c) == "meaning")
                add("definition", f"{term} {meaning}".strip())
            elif name == "example":
                for part in child:
                    if tag(part) not in SKIP_TAGS | {None}:
                        add("example", text_of(part))
            elif name == "exercise":
                counter[0] += 1
                for part in child:
                    if label == "worked" and tag(part) in {"problem", "solution"}:
                        add("worked", text_of(part))
                    elif tag(part) == "problem":
                        add("question", f"{counter[0]}. {text_of(part)}")
            elif name == "equation":
                add(label, text_of(child))
            elif name == "note":
                note_label = match_label(child.get("class"), NOTE_LABELS, label)
                if note_label:
                    walk(child, note_label)
            elif name == "section":
                section_label = match_label(child.get("class"), SECTION_LABELS, label)
                if section_label:
                    walk(child, section_label)
            elif name in {"para", "list"}:
                for note in child.xpath('.//*[local-name()="note"]'):
                    parent = note.getparent()
                    previous = note.getprevious()
                    if note.tail:
                        if previous is not None:
                            previous.tail = (previous.tail or "") + note.tail
                        else:
                            parent.text = (parent.text or "") + note.tail
                    parent.remove(note)
                add(label, text_of(child))
            else:
                walk(child, label)

    walk(root, "explanation")
    return blocks


def make_chunks(blocks):
    page, size = [], 0
    pages = [page]
    for label, text in blocks:
        label = MERGED_LABELS.get(label, label)
        for line in textwrap.wrap(text, 90):
            if size > PAGE_CHARS:
                page, size = [], 0
                pages.append(page)
            page.append((label, line))
            size += len(line)

    for lines in pages:
        position = 0
        for chunk in chunk_text("\n".join(line for _, line in lines)):
            shares, used = Counter(), 0
            while position < len(lines) and used + len(lines[position][1]) <= len(chunk):
                label, line = lines[position]
                shares[label] += len(line)
                used += len(line) + 1
                position += 1
            if len(chunk) < MIN_CHUNK_CHARS or not shares:
                continue
            total = sum(shares.values())
            label, count = shares.most_common(1)[0]
            yield label, count / total, chunk


def download(book, sources):
    folder = sources / f"osbooks-{book}"
    if not folder.exists():
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
             f"https://github.com/openstax/osbooks-{REPO_NAMES.get(book, book)}.git", str(folder)], check=True)
        subprocess.run(["git", "-C", str(folder), "sparse-checkout", "set", "modules"], check=True)
    return folder


def openstax_modules(book, sources):
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    for path in sorted((sources / f"osbooks-{book}" / "modules").glob("*/index.cnxml")):
        root = etree.parse(str(path), parser).getroot()
        if root.get("class") in {"preface", "appendix"}:
            continue
        content = root.xpath('./*[local-name()="content" or local-name()="glossary"]')
        abstracts = root.xpath('.//*[local-name()="metadata"]/*[local-name()="abstract"]')
        blocks = [("not_useful", text_of(a)) for a in abstracts if text_of(a)]
        for part in content:
            blocks += read_blocks(part)
        yield path.parent.name, blocks


def most_rows(label):
    return MAX_EXPLANATIONS_PER_BOOK if label == "explanation" else MAX_PER_BOOK_AND_LABEL


def sample_book(book, modules, min_purity):
    groups, seen = defaultdict(list), set()
    for module, blocks in modules:
        for label, purity, chunk in make_chunks(blocks):
            key = re.sub(r"\W+", "", chunk.lower())[:200]
            if purity >= min_purity and key not in seen:
                seen.add(key)
                groups[label].append([book, module, label, round(purity, 2), chunk])
    rows = []
    for label in sorted(groups):
        random.Random(f"{book}-{label}").shuffle(groups[label])
        rows += groups[label][:most_rows(label)]
    return rows, {label: len(items) for label, items in groups.items()}


def save(name, rows):
    with open(BASE_DIR / "data" / f"{name}.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["book", "module", "label", "purity", "text"])
        writer.writerows(rows)
    print(f"{name}: {len(rows)} chunks saved {dict(Counter(r[2] for r in rows))}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, default=BASE_DIR / "sources")
    args = ap.parse_args()
    args.sources.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda b: download(b, args.sources), TRAIN_BOOKS + TEST_BOOKS))

    for name, books, purity in (("train", TRAIN_BOOKS, MIN_TRAIN_PURITY), ("test", TEST_BOOKS, 0)):
        rows = []
        for book in books:
            book_rows, found = sample_book(book, openstax_modules(book, args.sources), purity)
            rows += book_rows
            print(f"{name:5} {book:32} found {found}")
        save(name, rows)


if __name__ == "__main__":
    main()
