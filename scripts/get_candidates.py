# Collects real passages from Project Gutenberg for the books listed in books.csv.
# Run: python get_candidates.py   -> writes candidates.csv (25 candidate passages per book).
# The final passages in real_training.csv / real_testing.csv were chosen and labelled from these candidates.
import os, re, time, requests, pandas as pd

os.makedirs("cache", exist_ok=True)
H = {"User-Agent": "Mozilla/5.0 (class project; dataset collection)"}
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1:
    IN = sys.argv[1]
else:
    IN = next((p for p in [os.path.join(HERE, "books.csv"), os.path.join(HERE, "..", "data", "books.csv"), "books.csv", os.path.join("data", "books.csv")] if os.path.exists(p)), "books.csv")
OUT = "candidates.csv"
books = list(pd.read_csv(IN).itertuples(index=False, name=None))

def get(url, params=None, timeout=60):
    for _ in range(3):
        try:
            r = requests.get(url, params=params, headers=H, timeout=timeout)
            if r.status_code == 200:
                return r
        except Exception as e:
            print("   retry:", type(e).__name__, flush=True)
            time.sleep(3)
    return None

def fetch(title, author):
    key = re.sub(r"\W+", "_", title)[:50]
    path, meta = f"cache/{key}.txt", f"cache/{key}.meta"
    if os.path.exists(path):
        return open(meta, encoding="utf-8").read(), open(path, encoding="utf-8").read()
    surname = author.split()[-1].lower()
    r = get("https://www.gutenberg.org/ebooks/search/", {"query": f"{title} {author.split()[-1]}", "submit_search": "Go!"})
    if not r:
        return None, None
    ids = []
    for i in re.findall(r'href="/ebooks/(\d+)"', r.text):
        if i not in ids:
            ids.append(i)
    for i in ids[:5]:
        t = get(f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt", timeout=120)
        time.sleep(1)
        if not t:
            continue
        t.encoding = "utf-8"
        head = t.text[:3000]
        am = re.search(r"Author:\s*(.+)", head)
        tm = re.search(r"Title:\s*(.+)", head)
        if am and surname in am.group(1).lower():
            gt = tm.group(1).strip() if tm else title
            open(path, "w", encoding="utf-8").write(t.text)
            open(meta, "w", encoding="utf-8").write(gt)
            return gt, t.text
    return None, None

def paragraphs(raw):
    m = re.search(r"\*\*\* ?START OF.*?\*\*\*", raw, re.S)
    if m: raw = raw[m.end():]
    e = re.search(r"\*\*\* ?END OF", raw)
    if e: raw = raw[:e.start()]
    out = []
    for p in re.split(r"\n\s*\n", raw):
        p = " ".join(p.split())
        n = len(p.split())
        if 60 <= n <= 120 and p[-1] in '.!?"”’' and not p.isupper() \
           and not re.search(r"chapter|illustration|\[|\*\*", p, re.I):
            out.append(p)
    return out

rows, missing = [], []
for i, (split, t, a) in enumerate(books, 1):
    print(f"[{i}/{len(books)}] {t} ...", flush=True)
    gt, raw = fetch(t, a)
    if not raw:
        print("   MISSING", flush=True)
        missing.append(f"{split} | {t} | {a}")
        continue
    ps = paragraphs(raw)
    step = max(1, len(ps) // 25)
    for p in ps[::step][:25]:
        rows.append([split, t, a, gt, p])
    print(f"   ok -> {gt} ({len(ps)} paragraphs)", flush=True)

pd.DataFrame(rows, columns=["split", "book_title", "author", "gutenberg_title", "text"]).to_csv(OUT, index=False, encoding="utf-8-sig")
open(OUT.replace(".csv", "_missing.txt"), "w", encoding="utf-8").write("\n".join(missing))
print(len(rows), "candidates;", len(missing), "books missing")