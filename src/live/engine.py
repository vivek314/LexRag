"""Question in, the few passages worth reading out."""
from __future__ import annotations
import gzip
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .embed import embed
from .law import translate
from .search import Index

KB = Path(__file__).resolve().parents[2] / "kb"
TOP_K = 6
MAX_PASSAGES = 8         # the most an answer is ever based on
MAX_PER_REF = 2          # stop one long section from filling every slot
STALE_WEIGHT = 0.45      # passages explaining the repealed law sink, but stay findable
GUIDE_WEIGHT = 0.94      # on a near tie, the law beats the guide
_REF = re.compile(r"\b(?:[Ss]ection (\d{1,3})(?=\D)|Schedule ([IVXL]+))")


@lru_cache(maxsize=1)
def library() -> Index:
    with gzip.open(KB / "chunks.json.gz") as f:
        chunks = json.load(f)
    return Index(chunks, np.load(KB / "vectors.f16").astype(np.float32))


@lru_cache(maxsize=1)
def section_parts() -> dict[str, list[int]]:
    """Passage numbers of every section, in reading order."""
    parts: dict[str, list[int]] = {}
    for i, c in enumerate(library().chunks):
        parts.setdefault(c["ref"], []).append(i)
    return parts


def _weight(c: dict) -> float:
    if c.get("stale"):
        return STALE_WEIGHT
    return GUIDE_WEIGHT if c.get("doc") == "sebi" else 1.0


def _pick(hits, chunks, k):
    used, out = {}, []
    for i, score, sim in hits:
        ref = (chunks[i].get("file"), chunks[i].get("ref"))
        if used.get(ref, 0) >= MAX_PER_REF:
            continue
        used[ref] = used.get(ref, 0) + 1
        out.append((i, sim))
        if len(out) == k:
            break
    return out


def find_in_library(question: str, k: int = TOP_K):
    """Search the tax law and the SEBI guide. Returns (passages, old-law notices)."""
    ix = library()
    query, notes = translate(question)
    hits = ix.search(query, weight=_weight)

    # "What does X mean?" - the Act defines its terms in section 2 as: “X” means ...
    term = r"\s+['\"“‘]?([a-z][a-z \-]{2,40}?)['\"”’]?(?=\s+(?:mean|defined|in the|under)\b|\s*[?,.]|$)"
    m = next((m for lead in (r"(?:meaning|definition) of(?: the| an?)?", r"\bdefine(?: the| an?)?",
                             r"\b(?:what|how) (?:is|are|does)(?: the| an?)?") for m in [re.search(lead + term, question.strip(), re.I)] if m), None)
    if m:
        term = f"“{m.group(1).strip().lower()}”"
        rows = [j for j, c in enumerate(ix.chunks) if c["ref"] == "Section 2" and re.search(re.escape(term) + r" (means|includes|shall have)", c["text"].lower())]
        hits = [(j, 9.0, float(ix.vec[j] @ ix.vec[j])) for j in rows] + [h for h in hits if h[0] not in rows]

    # A question that names a section should always see that section.
    named = {f"Section {m}" for m in re.findall(r"\bsection (\d{1,3})\b", query, re.I)}
    if named:
        first = {}
        for h in hits:
            r = ix.chunks[h[0]]["ref"]
            if r in named and r not in first:
                first[r] = h
        hits = [*first.values(), *(h for h in hits if h not in first.values())]
    picked = _pick(hits, ix.chunks, k)

    # Rules come with limits and exceptions a few lines later, so give the AI the whole leading
    # section when it is short, or the parts around the best match when it is long.
    lead_ref = next((ix.chunks[i]["ref"] for i, _ in picked if ix.chunks[i]["doc"] == "act"), None)
    if lead_ref and lead_ref != "Section 2" and ix.chunks[picked[0][0]]["doc"] == "act":
        kids = section_parts()[lead_ref]
        if len(kids) > 6:
            best = next(i for i, _ in picked if ix.chunks[i]["ref"] == lead_ref)
            kids = sorted({kids[0], *(j for j in (best - 1, best, best + 1, best + 2) if j in kids)})
        q = embed([query])[0]
        whole = [(j, float(ix.vec[j] @ q)) for j in kids]
        picked = [*whole, *(p for p in picked if p[0] not in kids)][: max(MAX_PASSAGES - 1, len(whole))]
    # The second section named in the results also gets its opening lines.
    ids = {i for i, _ in picked}
    second = next((n for n, (i, _) in enumerate(picked) if ix.chunks[i]["doc"] == "act" and ix.chunks[i]["ref"] not in (lead_ref, "Section 2")), None)
    if second is not None:
        parts = section_parts()[ix.chunks[picked[second][0]]["ref"]]
        new = [j for j in (parts if len(parts) <= 3 else parts[:1]) if j not in ids]
        q = embed([query])[0]
        picked[second:second] = [(j, float(ix.vec[j] @ q)) for j in new]
        ids.update(new)
    # The guide runs on from page to page, so bring the page after the best match.
    lead = picked[0][0] if picked else None
    if lead is not None and ix.chunks[lead]["doc"] == "sebi" and lead + 1 < len(ix.chunks) and lead + 1 not in ids:
        picked.insert(1, (lead + 1, float(ix.vec[lead + 1] @ embed([query])[0])))
    picked = picked[: MAX_PASSAGES - 1]   # one cross-reference may still join below

    # Passages of the same section read in order, opening first.
    by_ref: dict[str, list] = {}
    for p in picked:
        by_ref.setdefault(ix.chunks[p[0]]["ref"], []).append(p)
    queues = {r: iter(sorted(v)) for r, v in by_ref.items()}
    picked = [next(queues[ix.chunks[i]["ref"]]) for i, _ in picked]

    # Follow one cross-reference ("see section 515", "Schedule XV") out of the best passage.
    have = {ix.chunks[i]["ref"] for i, _ in picked}
    best = ix.chunks[picked[0][0]] if picked else None
    if best and best["doc"] == "act":
        refs = {f"Section {a}" if a else f"Schedule {b}" for a, b in _REF.findall(best["text"])} - have
        kids = [j for j, c in enumerate(ix.chunks) if c["ref"] in refs]
        if kids:
            kw, sims = ix.bm25(query), ix.vec @ embed([query])[0]
            j = max(kids, key=lambda j: float(kw[j]) / (float(kw.max()) or 1) + float(sims[j]))
            picked.append((j, float(sims[j])))
    return _scored(ix, query, picked), notes


@lru_cache(maxsize=8)
def _upload_index(key: tuple) -> Index:
    return Index([dict(zip(("text", "page", "end", "ref", "url", "file"), row)) for row in key])


def find_in_upload(question: str, docs: list[dict], k: int = TOP_K):
    """Search the documents a visitor added. Returns (passages, [])."""
    key = tuple((c["text"], c.get("page"), c.get("end"), c["ref"], c.get("url"), n)
                for n, d in enumerate(docs) for c in d["chunks"])
    ix = _upload_index(key)
    if len(ix.chunks) > k and re.search(r"\b(summar|overview|about this|(is|are|this|these) (documents?|files?|pages?) about|main points?|key points?)", question, re.I):
        # nothing to search for: read the opening of each document and samples of the rest
        starts = [next(i for i, c in enumerate(ix.chunks) if c["file"] == n) for n in range(len(docs))]
        step = (len(ix.chunks) - 1) / k
        spread = list(dict.fromkeys([*starts, starts[0] + 1, *(round(step * n) for n in range(1, k + 1))]))[: max(k + 1, len(starts))]
        return [dict(ix.chunks[i], sim=1.0, words=0.0) for i in spread], []
    return _scored(ix, question, _pick(ix.search(question), ix.chunks, k)), []


def _scored(ix: Index, query: str, picked):
    """Attach the two search scores (0 to 1) so the page can show why each passage was chosen."""
    kw = ix.bm25(query)
    top = float(kw.max()) or 1.0
    return [dict(ix.chunks[i], sim=round(s, 3), words=round(float(kw[i]) / top, 3)) for i, s in picked]
