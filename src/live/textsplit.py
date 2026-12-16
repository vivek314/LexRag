"""Turn raw page text into small, citable passages."""
from __future__ import annotations
import re

TARGET = 900     # characters we aim for per passage
HARD_MAX = 1300  # never longer than this

_SPACES = re.compile(r"[ \t ]+")


def clean(text: str) -> str:
    text = text.replace("­\n", "").replace("­", "").replace("\x00", "")
    text = re.sub(r"`\s*(?=\d)", "₹", text)          # the Act's PDF encodes ₹ as a backtick
    text = re.sub(r"\(\s+(\w{1,5})\s+\)", r"(\1)", text)  # "( a )" -> "(a)"
    text = re.sub(r"[\uf0a0-\uf0ff]", "•", text)          # bullets from a symbol font
    text = re.sub(r"[^\n]*\.{6,}[^\n]*\n?", "", text)   # dotted contents-page lines
    text = _SPACES.sub(" ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_BLOCK = re.compile(r"^(\(\w{1,5}\)|\[|\d{1,3} ?\.|[a-z]\. |[•●\-–*#]|[A-Z][^.]{3,70}\?$|Table|TABLE|Sl\.)")


def reflow(text: str) -> str:
    """Undo the line breaks a PDF puts in the middle of sentences."""
    out: list[str] = []
    for line in text.split("\n"):
        prev = out[-1] if out else ""
        wrapped = len(prev) >= 48 and not re.search(r"[.:;?!—]$", prev)
        if prev and line and (wrapped or re.match(r"^[a-z,]", line)) and not _BLOCK.match(line):
            out[-1] = prev[:-1] + line if re.search(r"[a-z]-$", prev) and line[0].islower() else f"{prev} {line}"
        else:
            out.append(line)
    return "\n".join(out)


def _pieces(text: str):
    """Yield lines, breaking any single line that is too long at sentence ends."""
    for line in text.split("\n"):
        while len(line) > HARD_MAX:
            cut = max(line.rfind(". ", 0, TARGET), line.rfind("; ", 0, TARGET))
            if cut < TARGET // 3:
                cut = line.rfind(" ", 0, TARGET)
            if cut < TARGET // 3:
                cut = TARGET
            yield line[:cut + 1].strip()
            line = line[cut + 1:].strip()
        yield line


def split(units: list[tuple[int, str]], target: int = TARGET, cross_pages: bool = True) -> list[tuple[int, int, str]]:
    """units = [(page, text)]. Returns [(first page, last page, passage)].

    With cross_pages, a rule that spans two pages stays in one passage.
    """
    out: list[tuple[int, int, str]] = []
    buf: list[tuple[int, str]] = []
    size = 0

    def flush(overlap: bool):
        nonlocal buf, size
        body = "\n".join(t for _, t in buf).strip()
        if body:
            on = [p for p, t in buf if t.strip()]
            out.append((on[0], on[-1], reflow(body)))
        tail: list[tuple[int, str]] = []
        if overlap:
            n = 0
            for p, t in reversed(buf):
                if n + len(t) > 160:
                    break
                tail.insert(0, (p, t))
                n += len(t)
        buf, size = tail, sum(len(t) for _, t in tail)

    for page, text in units:
        if not cross_pages and size > 200:
            flush(overlap=False)
        for line in _pieces(text):
            starts_block = bool(re.match(r"^(\(\w{1,4}\)|\d{1,3}\.|[•●\-–]|#|[A-Z][^.]{3,70}\?$)", line)) or not line
            if size + len(line) > HARD_MAX or (size >= target and starts_block):
                flush(overlap=True)
            buf.append((page, line))
            size += len(line) + 1
    flush(overlap=False)
    # fold a tiny trailing scrap into its neighbour
    if len(out) > 1 and len(out[-1][2]) < 120 and (cross_pages or out[-1][0] == out[-2][1]):
        a, _, t = out[-2]
        out[-2] = (a, out[-1][1], t + "\n" + out[-1][2])
        out.pop()
    return out
