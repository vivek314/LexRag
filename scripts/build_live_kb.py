"""Build the live demo's knowledge base: kb/chunks.json.gz + kb/vectors.f16

Run after changing the source documents:  python scripts/build_live_kb.py
"""
import gzip, json, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.live.embed import embed
from src.live.law import is_stale
from src.live.search import Index
from src.live.textsplit import clean, split

ACT = "Income-tax Act, 2025"
SEBI = "SEBI Financial Education Booklet"


def joined(doc):
    text, starts = "", []
    for p in doc["pages"]:
        starts.append((len(text), p["page_number"]))
        text += clean(p["text"]) + "\n"
    return text, starts


def units(text, starts, a, b):
    """Slice text[a:b] back into (page, text) pieces."""
    out = []
    for i, (s, page) in enumerate(starts):
        e = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        lo, hi = max(a, s), min(b, e)
        if lo < hi:
            out.append((page, text[lo:hi].strip("\n")))
    return out


def tidy(head):
    """Drop chapter labels and line-break hyphens that cling to a heading."""
    head = re.sub(r"^[A-Z]\.—.*?(?=(Deduction|Income|When|Tax|Power|Special|Rebate|General|Pass|Interest|Return|Assess|Notice|Method|Penalty|Appeal|Collection) ?[a-z])", "", head)
    head = re.sub(r"^(?:[A-Z][A-Z,’'\-]+ )+(?=[A-Z][a-z])", "", head)
    head = re.sub(r"(\w)- (?=[a-z])", r"\1", head)
    return re.sub(r"\d* ?\[ ?| ?\]", "", head).strip(" .") or "Untitled"


def act_chunks(doc):
    text, starts = joined(doc)
    sched = [(m.start(), m.group(1), m.group(2)) for m in
             re.finditer(r"^SCHEDULE ([IVXL]+)\n\[ ?See section ([^\]]+)\]", text, re.M)]
    main_end = sched[0][0]
    # sections run 1, 2, 3 ... so only accept the next number in order
    secs, last = [], 0
    for m in re.finditer(r"^(?:\d{1,3} )?(\d{1,3}) ?\. ?(?:\d{0,3} ?\[ ?)?(\(1\)|[A-Z])", text[:main_end], re.M):
        n = int(m.group(1))
        if last < n <= last + 3 and not re.match(r"(Substituted|Omitted|Inserted|Subs\.|Ins\.)", text[m.end() - 1:m.end() + 14]):
            line = text[:m.start()].rstrip("\n").split("\n")[-3:]
            head = line[-1].strip()
            h_start = m.start() - len(head) - 1
            # a two-line heading: the line above does not finish a sentence
            if len(line) > 1 and not re.search(r"[.;:—,]$|\d$", line[-2].strip()) and len(line[-2]) < 90 and line[-2][:1].isupper():
                h_start -= len(line[-2]) + 1
                head = line[-2].strip() + " " + head
            secs.append((m.start(), h_start, n, tidy(head)))
            last = n
    out = []
    for i, (a, _, n, head) in enumerate(secs):
        b = secs[i + 1][1] if i + 1 < len(secs) else main_end
        for page, end, t in split(units(text, starts, a, b)):
            out.append(dict(doc="act", page=page, end=end, ref=f"Section {n}", head=f"Section {n}. {head}", text=t))
    for i, (a, num, see) in enumerate(sched):
        b = sched[i + 1][0] if i + 1 < len(sched) else len(text)
        lines = text[a:a + 400].split("\n")[2:6]
        title = " ".join(l for l in lines if l.isupper())[:140].capitalize()
        for page, end, t in split(units(text, starts, a, b)):
            out.append(dict(doc="act", page=page, end=end, ref=f"Schedule {num}", head=f"Schedule {num} (see section {see.strip()}). {title}", text=t))
    print(f"{len(secs)} sections (last: {last}), {len(sched)} schedules")
    return out


def sebi_chunks(doc):
    out, chapter = [], ""
    for p in doc["pages"]:
        t = clean(p["text"])
        m = re.search(r"^Chapter \d+[^\n]{0,80}", t, re.M)
        if m:
            chapter = m.group(0)
        for page, _, s in split([(p["page_number"], t)]):
            if len(s) > 60:
                out.append(dict(doc="sebi", page=page, ref=f"Page {page}", head=chapter, text=s, **({"stale": True} if is_stale(s) else {})))
    return out


def main():
    load = lambda f: json.load(open(ROOT / "data/processed" / f, encoding="utf-8"))
    chunks = act_chunks(load("it_act_2025.json")) + sebi_chunks(load("sebi_financial_education_booklet.json"))
    for i, c in enumerate(chunks):
        c["id"] = i
    out = ROOT / "kb"
    out.mkdir(exist_ok=True)
    with gzip.GzipFile(out / "chunks.json.gz", "wb", mtime=0) as f:
        f.write(json.dumps(chunks, ensure_ascii=False).encode())
    with open(out / "vectors.f16", "wb") as f:   # .npy files are git-ignored in this repo
        np.save(f, embed([Index.full(c) for c in chunks]).astype(np.float16))
    print(len(chunks), "passages", {d: sum(c["doc"] == d for c in chunks) for d in ("act", "sebi")})


if __name__ == "__main__":
    main()
