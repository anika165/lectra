import argparse
import json
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lxml import etree, html

from collect_data import BASE_DIR, MIN_TRAIN_PURITY, sample_book, save, tag

PRESSBOOKS = "https://opentextbc.ca"
PRESSBOOKS_TRAIN = [
    "researchmethods", "socialpsychology", "strategicmanagement", "introconsumerbehaviour",
    "nursingpharmacology", "nursingnumeracy", "foundationsofphysics", "projectmanagement",
    "technicalwritingh5p", "writingforsuccessh5p", "basickitchenandfoodservicemanagement",
    "businesstechnicalmath", "foundationsdigitalmarketing", "studentsuccess",
]
PRESSBOOKS_TEST = ["introductorychemistry", "physicalgeology2ed", "humansecurity"]
PRETEXT_TRAIN = ["oscarlevin/discrete-book", "mitchkeller/applied-combinatorics"]
PRETEXT_TEST = ["davidaustinm/ula"]

BOX_LABELS = {"learning-objectives": "not_useful", "key-takeaways": "explanation",
              "exercises": "question", "examples": "example"}
EXAMPLE_TITLE = re.compile(r"\bexamples?\b|\bcase\b|scenario|\bsample\b|in practice|suppose|imagine", re.I)
HEADING_LABELS = [
    (r"reference|bibliograph|attribution|further reading|suggested reading|works cited|image desc|"
     r"media attrib|long desc|credits|additional resources", "not_useful"),
    (r"learning (objective|outcome)s?$", "objectives"),
    (r"^([\d.]+ )?((supplemental )?exercises?|exercise set|questions?|review questions?|practice set|"
     r"practice (questions?|exercises?)|discussion questions?|self-check|test yourself)\b", "question"),
    (r"^(worked )?examples?( [\d.]+.*|:.*)?$", "example"),
    (r"^(key terms|glossary|vocabulary)", "definition"),
    (r"^(exercise answers|solution|answer)", None),
]
PRETEXT_LABELS = {"definition": "definition", "example": "example", "exercise": "question",
                  "activity": "question", "exploration": "question", "investigation": "question",
                  "project": "question", "objectives": "not_useful", "references": "not_useful"}
HTML_SKIP = {"table", "figure", "img", "script", "style", "iframe", "template", "svg", "button", "sup"}
PRETEXT_SKIP = {"figure", "image", "table", "tabular", "title", "idx", "notation", "solution", "answer",
                "hint", "sage", "program", "latex-image", "description", "webwork", "fn", "docinfo"}


def clean(text):
    text = re.sub(r"\[/?latex\]|\\[()\[\]]", " ", text)
    text = re.sub(r"\\(?:d?frac)\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text)
    text = re.sub(r"\\(text|mathbf|mathrm|vec|bf)\b", " ", text)
    text = re.sub(r"\\([a-zA-Z]+)", r" \1 ", text)
    return re.sub(r"\s+", " ", re.sub(r"[{}$\\]", " ", text)).strip()


def plain_text(node, skip):
    parts = [node.text or ""]
    for child in node:
        if tag(child) not in skip | {None}:
            parts.append(plain_text(child, skip))
            if tag(child) in {"p", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "div", "dd", "dt"}:
                parts.append(" ")
        parts.append(child.tail or "")
    return "".join(parts)


def heading_label(text):
    for pattern, label in HEADING_LABELS:
        if re.search(pattern, text.strip().lower()):
            return label
    return "explanation"


def glossary_entries(page):
    root = html.fromstring(f"<div>{page}</div>")
    terms = {a.get("href", "").lstrip("#"): clean(plain_text(a, set()))
             for a in root.xpath('//a[contains(@class, "glossary-term")]')}
    for key, meaning in re.findall(r'glossary__definition"[^>]*data-id="([^"]+)"[^>]*>(.*?)<button', page, re.S):
        meaning = clean(plain_text(html.fromstring(f"<div>{meaning}</div>"), HTML_SKIP))
        if terms.get(key) and len(meaning) > 10:
            yield terms[key].lower(), f"{terms[key]} {meaning}"


def pressbooks_blocks(page):
    page = re.sub(r"<template.*?</template>", "", page, flags=re.S)
    page = re.sub(r'<span class="screen-reader-text" id="definition">definition</span>', "", page)
    root = html.fromstring(f"<div>{page}</div>")
    blocks = []

    def walk(node, label, boxed):
        current = label
        for child in node:
            name = tag(child)
            if name is None or name in HTML_SKIP:
                continue
            css = child.get("class") or ""
            box = re.search(r"textbox--(learning-objectives|key-takeaways|exercises|examples)", css)
            if box:
                box_label = BOX_LABELS[box[1]]
                if box_label == "example" and not EXAMPLE_TITLE.search(clean(plain_text(child, HTML_SKIP))[:120]):
                    box_label = "explanation"
                walk(child, box_label, True)
            elif re.fullmatch(r"h[1-6]", name):
                found = heading_label(plain_text(child, HTML_SKIP))
                if not boxed or found is None:
                    current = found
                else:
                    current = label
            elif name in {"p", "ul", "ol", "dl", "blockquote", "pre"}:
                text = clean(plain_text(child, HTML_SKIP))
                if current and len(text) > 2:
                    blocks.append(("not_useful" if current == "objectives" else current, text))
                if current == "objectives" and name in {"ul", "ol"}:
                    current = label
            elif "textbox__header" not in css:
                if current:
                    walk(child, current, boxed)

    walk(root, "explanation", False)
    return blocks


def pretext_blocks(root):
    blocks = []

    def walk(node, label):
        for child in node:
            name = tag(child)
            if name is None or name in PRETEXT_SKIP:
                continue
            if name in {"p", "li", "biblio"}:
                text = clean(plain_text(child, PRETEXT_SKIP))
                if len(text) > 2:
                    blocks.append((label, text))
            else:
                walk(child, PRETEXT_LABELS.get(name, label))

    walk(root, PRETEXT_LABELS.get(tag(root), "explanation"))
    return blocks


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "textbook-dataset-script"})
    with urllib.request.urlopen(request, timeout=40) as response:
        return json.load(response), int(response.headers.get("X-WP-TotalPages", 1))


def download_pressbook(book, sources):
    path = sources / f"pressbooks-{book}.json"
    if not path.exists():
        url = f"{PRESSBOOKS}/{book}/wp-json/pressbooks/v2/chapters?per_page=20&_fields=id,content&page="
        chapters, pages = fetch(url + "1")
        for page in range(2, pages + 1):
            chapters += fetch(url + str(page))[0]
        path.write_text(json.dumps([[c["id"], c["content"]["rendered"]] for c in chapters]))


def pressbooks_modules(book, sources):
    glossary = {}
    for module, page in json.loads((sources / f"pressbooks-{book}.json").read_text()):
        if page.strip():
            glossary.update(glossary_entries(page))
            yield module, pressbooks_blocks(page)
    yield "glossary", [("definition", glossary[term]) for term in sorted(glossary)]


def download_pretext(repo, sources):
    folder = sources / repo.split("/")[1]
    if not folder.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{repo}.git",
                        str(folder)], check=True)


def pretext_modules(repo, sources):
    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=True)
    folder = sources / repo.split("/")[1]
    for path in sorted([*folder.rglob("*.ptx"), *folder.rglob("*.xml")]):
        root = etree.parse(str(path), parser).getroot()
        if root is not None:
            yield path.stem, pretext_blocks(root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, default=BASE_DIR / "sources")
    args = ap.parse_args()
    args.sources.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda b: download_pressbook(b, args.sources), PRESSBOOKS_TRAIN + PRESSBOOKS_TEST))
        list(pool.map(lambda r: download_pretext(r, args.sources), PRETEXT_TRAIN + PRETEXT_TEST))

    for name, pressbooks, pretext, purity in (
            ("train_more", PRESSBOOKS_TRAIN, PRETEXT_TRAIN, MIN_TRAIN_PURITY),
            ("test_more", PRESSBOOKS_TEST, PRETEXT_TEST, 0)):
        rows = []
        modules = [(b, pressbooks_modules(b, args.sources)) for b in pressbooks]
        modules += [(r.split("/")[1], pretext_modules(r, args.sources)) for r in pretext]
        for book, content in modules:
            book_rows, found = sample_book(book, content, purity)
            rows += book_rows
            print(f"{name:10} {book:38} {found}")
        save(name, rows)


if __name__ == "__main__":
    main()
