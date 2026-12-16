"""Live demo tests. No network and no API key needed:  pytest tests/test_live.py"""
import asyncio, io, json, sys, zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from api.index import app
from src.live import chat, ingest, llm
from src.live.engine import find_in_library
from src.live.law import OLD_TO_NEW, translate

client = TestClient(app)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    import api.index as m
    m._hits.clear(); chat._cache.clear(); llm._resting.clear()


def fake(reply):
    async def stream(messages, max_tokens=0):
        fake.seen = messages
        yield "model", "fake"
        for i in range(0, len(reply), 3):
            yield "text", reply[i:i + 3]
    return stream


def ask(**body):
    r = client.post("/api/ask", json=body)
    return r, [json.loads(l) for l in r.text.splitlines()] if r.status_code == 200 else []


def test_old_section_is_translated():
    q, notes = translate("What is the 80C limit?")
    assert "123" in q and notes == [{"old": "Section 80C", "new": "Section 123"}]
    assert translate("section 80 of the act")[1] == []


def test_every_translation_points_at_a_real_section():
    from src.live.engine import section_parts
    assert all(f"Section {new}" in section_parts() for new, _ in OLD_TO_NEW.values())


def test_current_law_beats_the_outdated_guide():
    found, _ = find_in_library("Under which section can I claim life insurance and PPF?")
    assert found[0]["doc"] == "act" and any(c["ref"] == "Section 123" for c in found)


def test_answer_streams_with_sources(monkeypatch):
    monkeypatch.setattr(llm, "stream", fake("The limit is **₹150,000** [P1]."))
    _, ev = ask(question="What is the limit for 80C now?")
    assert [e["t"] for e in ev][:2] == ["note", "sources"]
    assert "".join(e["v"] for e in ev if e["t"] == "text") == "The limit is **₹1,50,000** [1]."
    assert ev[-1]["t"] == "done"


@pytest.mark.parametrize("reply", ["NOT_FOUND", " NOT_FOUND.", "**NOT_FOUND**"])
def test_refuses_instead_of_guessing(monkeypatch, reply):
    monkeypatch.setattr(llm, "stream", fake(reply))
    _, ev = ask(question="What is the US standard deduction?")
    assert any(e["t"] == "refused" for e in ev) and not any(e["t"] == "text" for e in ev)


def test_ai_outage_still_shows_passages(monkeypatch):
    async def down(*a, **k):
        raise llm.Unavailable("x")
        yield
    monkeypatch.setattr(llm, "stream", down)
    _, ev = ask(question="What is a mutual fund?")
    assert {"sources", "passages_only", "done"} <= {e["t"] for e in ev}


def test_short_answers_are_not_lost(monkeypatch):
    monkeypatch.setattr(llm, "stream", fake("No [1]."))
    assert "No [1]." in "".join(e.get("v", "") for e in ask(question="Is 80C still valid?")[1])


def docx(text):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                   + "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in text) + "</w:body></w:document>")
    return b.getvalue()


def test_reads_pdf_docx_txt_and_answers_from_them(monkeypatch):
    pdf = (ROOT / "web/sample-handbook.pdf").read_bytes()
    body = {}
    for name, data in (("h.pdf", pdf), ("h.docx", docx(["Refunds are paid within 14 days of the return.", "Shipping is free above 999."])),
                       ("h.txt", b"Refunds are paid within 14 days of the return. Shipping is free above 999 rupees.")):
        r = client.post("/api/file", files={"file": (name, data)})
        assert r.status_code == 200, r.text
        body[name] = r.json()
    assert body["h.pdf"]["pages"] == 4
    assert all(c["page"] == c["end"] for c in body["h.pdf"]["chunks"])
    monkeypatch.setattr(llm, "stream", fake("Two days a week [1]."))
    _, ev = ask(question="How many days can I work from home?", docs=[body["h.txt"], body["h.pdf"]])
    src = next(e for e in ev if e["t"] == "sources")["items"]
    assert "up to 2 days a week" in src[0]["text"] and src[0]["page"] == 1 and src[0]["file"] == 1


@pytest.mark.parametrize("name,data", [("a.exe", b"MZ"), ("a.pdf", b"%PDF-broken"), ("a.docx", b"nope"), ("a.txt", b" ")])
def test_bad_files_get_a_clear_message(name, data):
    r = client.post("/api/file", files={"file": (name, data)})
    assert r.status_code == 400 and r.json()["error"]


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://localhost:80", "http://169.254.169.254/latest/meta-data", "http://[::1]/",
                                 "http://10.0.0.5/x", "file:///etc/passwd", "http://example.com:22/", "http://2130706433/", "http://u:p@example.com/"])
def test_private_addresses_are_refused(url):
    with pytest.raises(ingest.Unreadable):
        asyncio.run(ingest.read_url(url))


def test_bad_requests():
    assert client.post("/api/ask", content=b"{").status_code == 400
    assert ask(question="  ")[0].status_code == 400
    assert ask(question="x", docs=[{"chunks": "no"}])[0].status_code == 400
    assert client.get("/api/health").json()["passages"] > 2000
    for f in ("/", "/app.js", "/style.css", "/fonts/sans.woff2", "/sample-handbook.pdf"):
        assert client.get(f).status_code == 200
    for f in ("/law/23.pdf", "/vendor/pdf.min.mjs", "/vendor/wasm/openjpeg.wasm", "/match.js"):
        assert client.get(f).status_code == 200
    for f in ("/../requirements.txt", "/%2e%2e/requirements.txt", "/..%2f.env", "/nope.js", "/api/nope"):
        assert client.get(f).status_code in (404, 200) and "fastapi==" not in client.get(f).text
    assert "default-src 'self'" in client.get("/").headers["content-security-policy"]
    assert "env" not in client.get("/../.env.example").text.lower()[:50]


def test_too_many_questions():
    codes = [client.post("/api/ask", json={"question": "hi"}).status_code for _ in range(22)]
    assert codes[-1] == 429


def test_follow_up_questions_are_split_from_the_answer(monkeypatch):
    monkeypatch.setattr(llm, "stream", fake("It is 182 days [P1].\n>>> What about 60 days? | Who counts as a crew member?"))
    _, ev = ask(question="How many days make me resident?")
    assert "".join(e["v"] for e in ev if e["t"] == "text") == "It is 182 days [1]."
    assert next(e for e in ev if e["t"] == "next")["items"] == ["What about 60 days?", "Who counts as a crew member?"]


def test_reads_linked_pages_on_the_same_site_only(monkeypatch):
    site = {"https://s.test/help/": ("text/html", b"<title>Help</title><nav>Menu</nav><p>You can return items within 30 days of delivery.</p>"
                                     b"<a href='/help/ship'>s</a><a href='https://evil.test/x'>e</a><a href='/login'>l</a><a href='/help/private'>p</a>"),
            "https://s.test/robots.txt": ("text/plain", b"User-agent: *\nDisallow: /help/private"),
            "https://s.test/help/ship": ("text/html", b"<title>Shipping</title><p>Shipping takes 4 working days across India.</p>")}
    seen = []

    async def get(client, url):
        seen.append(url)
        return (url, *site[url])
    monkeypatch.setattr(ingest, "_get", get)
    r = asyncio.run(ingest.read_url("https://s.test/help/", linked=True))
    assert r["sites"] == 2 and {c["ref"] for c in r["chunks"]} == {"Help", "Shipping"}
    assert "https://s.test/help/private" not in seen and not any("evil" in u or "login" in u for u in seen)


def test_every_page_of_the_law_is_available():
    from pypdf import PdfReader
    assert sum(len(PdfReader(p).pages) for p in (ROOT / "web/law").glob("*.pdf")) == 686


def test_odd_citation_marks_become_plain_ones(monkeypatch):
    monkeypatch.setattr(llm, "stream", fake("It is **182 days**\u3010P1\u2020L2-L3\u3011. Also 60 days [P2, P3]. See (3) [P4].\n>>> What is a tax year?"))
    _, ev = ask(question="How many days make me resident in India?")
    assert "".join(e["v"] for e in ev if e["t"] == "text") == "It is **182 days**[1]. Also 60 days [2][3]. See (3) [4]."


def test_a_short_section_is_read_whole():
    for q, ref in (("Can I claim rent if I don't get HRA?", "Section 134"), ("How much health insurance can I deduct for my parents?", "Section 126")):
        found, _ = find_in_library(q)
        text = " ".join(c["text"] for c in found if c["ref"] == ref)
        assert found[0]["ref"] == ref and len(found) <= 8
        assert ("25% of total income" in text) if ref == "Section 134" else ("₹50000 for ₹25000" in text)


def test_waits_briefly_when_rate_limited(monkeypatch):
    import httpx
    calls = []

    async def one(client, base, key, model, messages, n):
        calls.append(model)
        if len(calls) == 1:
            raise httpx.HTTPStatusError("429", request=None, response=httpx.Response(429, headers={"retry-after": "0"}))
        yield "model", model
        yield "text", "Hello there [1]."
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setattr(llm, "_one", one)

    async def run():
        return [v async for _, v in llm.stream([])]
    assert asyncio.run(run())[-1] == "Hello there [1]." and calls[0] == calls[1]


def test_rupees_are_written_the_indian_way():
    out = chat._Splitter(rupees=True)
    text = "".join(out.feed(c) for c in "Up to ₹150,000, then ₹12000000 or ₹500 and ₹5,000 a month.") + out.finish()[0]
    assert text == "Up to ₹1,50,000, then ₹1,20,00,000 or ₹500 and ₹5,000 a month."
