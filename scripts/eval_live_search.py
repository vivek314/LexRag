"""Does search bring back the right page? Runs offline, no API key.

For each of the 26 answerable test questions, checks whether a passage containing the sentence
that answers it is among the results, for three ways of searching. The two simple searches get 8 passages, the most LexRAG ever uses.
Run:  python scripts/eval_live_search.py
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.live.embed import embed
from src.live.engine import find_in_library, library

# The words that actually answer each question. A result only counts if a passage contains them.
PROOF = {
    "sl-01": "come into force on the 1st april", "sl-02": "up to a limit of ₹5 lakhs|limit of ₹ 5 lakhs", "sl-03": "does not exceed ₹150000",
    "vm-01": "one hundred and eighty-two days or more in that tax year", "vm-02": "previously earned interest", "vm-03": "nominees will receive the",
    "sp-01": "466", "sp-02": "one hundred and eighty-two days or more in that tax year", "sp-03": "letting for residential purpose",
    "cr-01": "meaning assigned to it in section 515", "cr-02": "enumerated in schedule xv|schedule xv [ see section 123]", "cr-03": "payable as per chapter xix-c",
    "sa-01": "enumerated in schedule xv|schedule xv [ see section 123]", "sa-02": "126. (1) an assessee", "sa-03": "“tax year” means the twelve months",
    "sa-04": "may be called the income-tax act, 2025|act, 1961 (43 of 1961) is hereby repealed", "ha-01": "133. (1) in computing", "ha-02": "153. (1) an assessee",
    "ha-03": "124. (1) where", "ha-04": "interest payable", "hl-01": "₹75000|₹ 75000|75000 or the salary", "hl-02": "credit information bureau",
    "hv-01": "diversification is", "hv-02": "systematic investment plan", "hs-01": "body of individuals, no deduction", "hc-01": "(13)",
}


def flat(t):
    return " ".join(t.lower().split())


def ok(case, chunks):
    return any(p in flat(c["text"]) for c in chunks for p in PROOF[case["id"]].split("|"))


def main():
    ix, tally, misses = library(), {}, []
    cases = [json.loads(l) for f in ("golden_set", "heldout_set") for l in open(ROOT / f"input data/{f}.jsonl", encoding="utf-8")]
    cases = [c for c in cases if c["source_doc"]]
    stale = [c for c in cases if c["category"] == "stale_vs_authoritative"]
    for c in cases:
        q = c["question"]
        meaning = [ix.chunks[i] for i in np.argsort(-(ix.vec @ embed([q])[0]))[:8]]
        keyword = [ix.chunks[i] for i in np.argsort(-ix.bm25(q))[:8]]
        full, _ = find_in_library(q)
        for name, res in (("meaning only", meaning), ("keywords only", keyword), ("LexRAG", full)):
            t = tally.setdefault(name, dict(found=0, old=0))
            t["found"] += ok(c, res)
            t["old"] += c in stale and bool(res[0].get("stale"))
            if name == "LexRAG" and not ok(c, res):
                misses.append((c["id"], q, [r["ref"] for r in res]))
    for name, t in tally.items():
        print(f"{name:14} right passage found {t['found']}/{len(cases)}   repealed law ranked first {t['old']}/{len(stale)}")
    fresh = [json.loads(l) for l in open(ROOT / "input data/visitor_set.jsonl", encoding="utf-8")]
    for name, fn in (("meaning only", lambda q: [ix.chunks[i] for i in np.argsort(-(ix.vec @ embed([q])[0]))[:8]]),
                     ("keywords only", lambda q: [ix.chunks[i] for i in np.argsort(-ix.bm25(q))[:8]]),
                     ("LexRAG", lambda q: find_in_library(q)[0])):
        bad = [(c["id"], c["question"]) for c in fresh if not any(c["proof"] in flat(x["text"]) for x in fn(c["question"]))]
        print(f"{name:14} everyday questions {len(fresh) - len(bad)}/{len(fresh)}", [b[0] for b in bad])
    for m in misses:
        print("  missed", *m)


if __name__ == "__main__":
    main()
