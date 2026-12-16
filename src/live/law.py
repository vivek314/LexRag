"""What makes this assistant a *tax* assistant: it knows which law was replaced.

The Income-tax Act, 1961 was repealed on 1 April 2026. People (and older guides) still
use its section numbers, so we translate them to the 2025 Act before searching.
Every target below was checked against the section heading in the 2025 Act.
"""
from __future__ import annotations
import re

OLD_TO_NEW = {
    "80C": ("123", "life insurance premia provident fund"), "80CCC": ("123", "deferred annuity provident fund"),
    "80CCD": ("124", "contribution to pension scheme"), "80CCH": ("125", "Agnipath scheme"),
    "80D": ("126", "health insurance premia"), "80DD": ("127", "maintenance medical treatment dependant disability"),
    "80DDB": ("128", "medical treatment specified disease"), "80E": ("129", "interest on loan higher education"),
    "80EE": ("130", "interest on loan residential house property"), "80EEA": ("131", "interest on loan house property"),
    "80EEB": ("132", "purchase of electric vehicle"), "80G": ("133", "donations charitable institutions"),
    "80GG": ("134", "rents paid"), "80GGC": ("137", "contributions to political parties"),
    "80JJAA": ("146", "additional employee cost"), "80TTA": ("153", "interest on deposits"),
    "80TTB": ("153", "interest on deposits senior citizen"), "80U": ("154", "person with disability"),
    "87A": ("156", "rebate of income-tax individuals"), "44AB": ("63", "tax audit"),
    "44AD": ("58", "presumptive basis business"), "44ADA": ("58", "presumptive basis profession"),
    "44AE": ("58", "presumptive basis goods carriage"), "115BAC": ("202", "new tax regime individuals"),
    "111A": ("196", "short-term capital gains"), "112A": ("198", "long-term capital gains"),
    "24(B)": ("22", "house property interest borrowed capital"),
}
_OLD = re.compile(r"(?<![\w.])(80[A-Z]{1,4}|87A|44A[BDE]A?|115BAC|111A|112A|24\(b\))(?![A-Za-z0-9])", re.I)
_YEARS = re.compile(r"\b(previous|assessment) years?\b", re.I)
_STALE = re.compile(r"\b80\s?[CDEGTU][A-Z]{0,3}\b|\b(assessment|previous) year\b|Act,? ?\(?(IT Act\)?,? )?1961|Section 24\b|Section 10 ?\(")


def is_stale(text: str) -> bool:
    """True when a passage explains the repealed 1961 law."""
    return bool(_STALE.search(text))


# Everyday words -> the words the Act uses
SHORT = {"ppf": "provident fund", "epf": "provident fund", "premiums": "premia", "premium": "premia", "nps": "pension scheme",
         "hra": "house rent allowance", "ltcg": "long-term capital gains", "stcg": "short-term capital gains",
         "elss": "equity shares mutual fund", "fd": "fixed deposit", "tds": "deduction of tax at source",
         "itr": "return of income", "complain": "complaint grievance", "complaints": "complaint grievance", "slabs": "rates of income-tax", "sip": "systematic investment plan", "claim": "deduction"}


def translate(question: str) -> tuple[str, list[dict]]:
    """Returns (search query in current terms, notices to show the reader)."""
    notes, extra = [], []

    def swap(m):
        old = re.sub(r"\s", "", m.group(1)).upper()
        if old not in OLD_TO_NEW:
            return m.group(0)
        new, about = OLD_TO_NEW[old]
        label = "24(b)" if old == "24(B)" else old
        if not any(n["old"] == f"Section {label}" for n in notes):
            notes.append({"old": f"Section {label}", "new": f"Section {new}"})
        extra.append(f"section {new} {about}")
        return new

    # "I don't get HRA" should not search for HRA
    question = re.sub(r"\b(?:without|(?:do not|don['’]?t|did not|didn['’]?t) (?:get|have|receive|own)|not (?:getting|receiving)|no)\s+(?:any |an? )?\w+", " ", question, flags=re.I)
    q = _OLD.sub(swap, question)
    if _YEARS.search(q):
        notes.append({"old": "Previous year and assessment year", "new": "Tax year (Section 3)"})
        q = _YEARS.sub("tax year", q)
        extra.append("definition of tax year twelve months period financial year")
    about_the_act = not re.search(r"\bsection|deduct|exempt|rebate", q, re.I) and re.search(
        r"\b(which|what|current|new)\b.{0,25}\b(act|law)\b.{0,40}\b(govern|appl|replac|force)|\b1961\b|\brepeal|\bact\b.{0,20}\bforce", q, re.I)
    if not about_the_act:    # the Act's own name is in every other passage, so it only adds noise
        q = re.sub(r"\b(under|in|of|by)? ?(the )?(current |new )*(indian? )?(income[- ]tax (act|law)(, ?2025)?|2025 act)\b", " ", q, flags=re.I)
    else:
        extra.append("this Act may be called the Income-tax Act, 2025 come into force; Income-tax Act, 1961 hereby repealed")
    extra += [SHORT[w] for w in dict.fromkeys(re.findall(r"[a-z]+", question.lower())) if w in SHORT]
    return " ".join([q, *extra]).strip(), notes
