"""LexRAG live demo: one FastAPI app that serves the page and the chat API."""
import asyncio
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from src.live import chat, engine, llm
from src.live.ingest import MAX_BYTES, Unreadable, read_file, read_url

app = FastAPI(title="LexRAG", docs_url=None, redoc_url=None, openapi_url=None)
WEB = (ROOT / "web").resolve()
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
         ".woff2": "font/woff2", ".pdf": "application/pdf", ".svg": "image/svg+xml", ".png": "image/png", ".ttf": "font/ttf",
         ".pfb": "application/octet-stream", ".wasm": "application/wasm"}
MAX_DOCS, MAX_DOC_CHARS = 5, 900_000
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
                               "img-src 'self' data: blob:; font-src 'self' data: blob:; connect-src 'self' blob:; object-src 'none'; "
                               "base-uri 'none'; form-action 'self'; frame-ancestors 'self'",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "strict-origin-when-cross-origin",
}
_hits: dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def security_headers(req: Request, call_next):
    res = await call_next(req)
    res.headers.update(HEADERS)
    return res


def _too_fast(req: Request, limit=20) -> bool:
    ip = req.headers.get("x-real-ip") or (req.client.host if req.client else "?")
    q, now = _hits[ip], time.time()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    if len(_hits) > 5000:
        _hits.clear()
    return False


def _problem(msg, code=400):
    return JSONResponse({"error": msg}, status_code=code)


def _valid_docs(raw) -> list[dict]:
    """The browser holds the visitor's documents and sends them back, so check their shape."""
    docs, size = [], 0
    for d in raw[:MAX_DOCS] if isinstance(raw, list) else []:
        chunks = []
        for c in d.get("chunks", [])[:900] if isinstance(d, dict) and isinstance(d.get("chunks"), list) else []:
            if not (isinstance(c, dict) and isinstance(c.get("text"), str) and c["text"].strip()):
                continue
            text = c["text"][:1500]
            size += len(text)
            if size > MAX_DOC_CHARS:
                break
            page, end = (v if isinstance(v, int) else None for v in (c.get("page"), c.get("end")))
            url = c.get("url")
            chunks.append({"text": text, "page": page, "end": end, "ref": str(c.get("ref") or "")[:80],
                           "url": url[:500] if isinstance(url, str) and url.startswith(("https://", "http://")) else None})
        if chunks:
            docs.append({"name": str(d.get("name") or "Your document")[:120], "chunks": chunks})
    return docs


@app.post("/api/ask")
async def ask(req: Request):
    if _too_fast(req):
        return _problem("That's a lot of questions at once. Wait a minute, then ask again.", 429)
    try:
        body = await req.json()
        question = str(body.get("question") or "").strip()[:500]
        history = [{"role": h["role"], "content": str(h["content"])[:1500]} for h in (body.get("history") or [])[-6:]
                   if h.get("role") in ("user", "assistant")]
        raw = body.get("docs")
    except Exception:
        return _problem("The question could not be read. Try again.")
    if not question:
        return _problem("Type a question first.")
    docs = None
    if raw is not None:
        docs = _valid_docs(raw)
        if not docs:
            return _problem("Your documents were lost. Add them again.")

    async def lines():
        try:
            async for e in chat.events(question, history, docs):
                yield json.dumps(e, ensure_ascii=False) + "\n"
        except Exception as e:
            print("ask failed:", type(e).__name__, e, flush=True)
            yield json.dumps({"t": "error", "v": "The answer stopped part-way. Ask again."}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/openers")
async def openers(req: Request):
    """Suggested first questions for a newly added document."""
    if _too_fast(req):
        return {"questions": []}
    try:
        docs = _valid_docs([(await req.json()).get("doc")])
        return {"questions": await asyncio.wait_for(chat.openers(docs[0]), 12) if docs else []}
    except Exception:
        return {"questions": []}


@app.post("/api/file")
async def add_file(req: Request, file: UploadFile = File(...)):
    if _too_fast(req):
        return _problem("Too many files at once. Wait a minute, then try again.", 429)
    try:
        return await asyncio.to_thread(read_file, file.filename or "document", await file.read(MAX_BYTES + 1))
    except Unreadable as e:
        return _problem(str(e))


@app.post("/api/url")
async def add_url(req: Request):
    if _too_fast(req):
        return _problem("Too many pages at once. Wait a minute, then try again.", 429)
    try:
        body = await req.json()
        return await read_url(str(body.get("url") or "")[:2000], linked=bool(body.get("linked")))
    except Unreadable as e:
        return _problem(str(e))
    except Exception as e:
        print("url failed:", type(e).__name__, flush=True)
        return _problem("That page could not be read. Try another one.")


@app.get("/api/health")
async def health():
    """Open this after deploying: both values should be true."""
    return {"ok": True, "version": 3, "passages": len(engine.library().chunks), "ai_key_set": bool(llm._candidates())}


@app.get("/{name:path}")
async def site(name: str):
    path = (WEB / (name or "index.html")).resolve()
    if path.is_file() and path.is_relative_to(WEB) and path.suffix in TYPES:
        fixed = path.suffix in (".woff2", ".mjs", ".pdf", ".ttf", ".pfb", ".wasm")
        cache = "public, max-age=31536000, immutable" if fixed else "public, max-age=0, must-revalidate"
        return FileResponse(path, media_type=TYPES[path.suffix], headers={"Cache-Control": cache})
    if name.startswith("api/") or "." in name.rsplit("/", 1)[-1]:
        return _problem("Not found", 404)
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "public, max-age=0, must-revalidate"})
