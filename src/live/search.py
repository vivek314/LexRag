"""Hybrid search: exact words (BM25) + meaning (vectors), merged by rank."""
from __future__ import annotations
import math
import re
from collections import Counter, defaultdict

import numpy as np

from .embed import embed

STOP = set("""a an and are as at be been but by can could did do does for from had has have how i if in into is it its
me my of on or our shall should so such than that the their them then there these they this those to under up was we were
what when where which who whom why will with would you your about any get got just like much many tell please explain""".split())
_WORD = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    for suf, rep in (("iums", "ium"), ("ies", "y"), ("sses", "ss"), ("ing", ""), ("ments", "ment"), ("ed", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 4 and not w.endswith("ss"):
            return w[: len(w) - len(suf)] + rep
    return w


def words(text: str) -> list[str]:
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in STOP]


class Index:
    """chunks: dicts with at least `text`; optional `head` is searched with extra weight."""

    K1, B, RRF = 1.4, 0.72, 60

    def __init__(self, chunks: list[dict], vectors: np.ndarray | None = None):
        self.chunks = chunks
        self.vec = vectors if vectors is not None else embed([self.full(c) for c in chunks])
        self.post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lens = []
        for i, c in enumerate(chunks):
            toks = words(c["text"]) + words(c.get("head") or "") * 2
            lens.append(len(toks))
            for w, n in Counter(toks).items():
                self.post[w].append((i, n))
        self.len = np.array(lens or [1], dtype=np.float32)
        self.avg = float(self.len.mean()) or 1.0

    @staticmethod
    def full(c: dict) -> str:
        return f"{c.get('head') or ''}\n{c['text']}".strip()

    def bm25(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.chunks), dtype=np.float32)
        N = len(self.chunks)
        for w, qn in Counter(words(query)).items():
            post = self.post.get(w)
            if not post:
                continue
            idf = math.log(1 + (N - len(post) + 0.5) / (len(post) + 0.5))
            for i, n in post:
                s[i] += min(qn, 2) * idf * n * (self.K1 + 1) / (
                    n + self.K1 * (1 - self.B + self.B * self.len[i] / self.avg))
        return s

    def search(self, query: str, pool: int = 40, weight=None) -> list[tuple[int, float, float]]:
        """Returns [(chunk index, fused score, cosine similarity)], best first."""
        if not self.chunks:
            return []
        kw, sim = self.bm25(query), self.vec @ embed([query])[0]
        fused: dict[int, float] = defaultdict(float)
        for r, i in enumerate(np.argsort(-kw)[:pool]):
            if kw[i] > 0:
                fused[int(i)] += 1.0 / (self.RRF + r)
        for r, i in enumerate(np.argsort(-sim)[:pool]):
            fused[int(i)] += 0.8 / (self.RRF + r)
        # small bonus for strength, so a very clear keyword hit is not flattened by ranks
        top = float(kw.max()) or 1.0
        out = [(i, (f + 0.012 * float(kw[i]) / top) * (weight(self.chunks[i]) if weight else 1.0), float(sim[i]))
               for i, f in fused.items()]
        return sorted(out, key=lambda x: -x[1])
