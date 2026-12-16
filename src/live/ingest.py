"""Read a visitor's PDF, DOCX, TXT or web page into passages. Nothing is stored."""
from __future__ import annotations
import asyncio
import io
import ipaddress
import re
import socket
import zipfile
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree

import httpx

from .textsplit import clean, split

MAX_BYTES = 4_000_000      # Vercel refuses request bodies above 4.5 MB
MAX_CHARS = 350_000        # roughly a 150-page document
MAX_UNZIPPED = 40_000_000
MAX_PAGES = 8              # pages read from one website
AGENT = "LexRAG-demo/3.0"


class Unreadable(Exception):
    """Message is shown to the visitor as is."""


def read_file(name: str, data: bytes) -> dict:
    if len(data) > MAX_BYTES:
        raise Unreadable("That file is over 4 MB. Try a smaller one.")
    ext = name.lower().rsplit(".", 1)[-1]
    try:
        if data[:5] == b"%PDF-" or ext == "pdf":
            units, paged = _pdf(data), True
        elif ext == "docx":
            units, paged = [(0, _docx(data))], False
        elif ext in ("txt", "md", "text"):
            units, paged = [(0, data.decode("utf-8", errors="replace"))], False
        else:
            raise Unreadable("This demo reads PDF, DOCX and TXT files.")
    except Unreadable:
        raise
    except Exception as e:
        print("ingest failed:", type(e).__name__, flush=True)
        raise Unreadable("That file could not be opened. It may be damaged or password-protected.")
    return _pack(name, units, paged)


def _pack(name, units, paged) -> dict:
    total, kept, cut = 0, [], False
    for page, text in units:
        text = clean(text)
        if total + len(text) > MAX_CHARS:
            kept.append((page, text[:MAX_CHARS - total]))
            cut = True
            break
        total += len(text)
        kept.append((page, text))
    if sum(len(t) for _, t in kept) < 40:
        raise Unreadable("No readable text found. Scanned pages need OCR, which this demo does not run."
                         if paged else "No readable text found.")
    chunks = [{"text": t, "page": a or None, "end": b or None, "ref": f"Page {a}" if a else f"Part {i}"}
              for i, (a, b, t) in enumerate(split(kept, target=650, cross_pages=False), 1)]
    return {"name": name[:120], "chunks": chunks, "pages": len(units) if paged else None, "cut": cut}


def _pdf(data):
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise Unreadable("That PDF is password-protected.")
    out, size = [], 0
    for i, page in enumerate(reader.pages, 1):
        t = page.extract_text() or ""
        out.append((i, t))
        size += len(t)
        if size > MAX_CHARS or i >= 400:
            break
    return out


def _docx(data):
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > MAX_UNZIPPED:
            raise Unreadable("That document is too large for the demo.")
        xml = z.read(info)
    if b"<!DOCTYPE" in xml[:2000]:
        raise Unreadable("That file could not be opened.")
    paras = []
    for p in ElementTree.fromstring(xml).iter(f"{w}p"):
        t = "".join((n.text or "") if n.tag == f"{w}t" else "\t" if n.tag == f"{w}tab" else "\n" if n.tag == f"{w}br" else ""
                    for n in p.iter())
        paras.append(t)
    return "\n".join(paras)


class _Page(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "template", "iframe", "form", "button", "select"}
    BLOCK = {"p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "section", "article", "blockquote", "pre", "dd", "dt"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.title, self.in_title = [], 0, "", False
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.skip += tag in self.SKIP
        if tag == "a" and len(self.links) < 400:
            self.links += [v for k, v in attrs if k == "href" and v]
        self.in_title = tag == "title"
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        self.skip = max(0, self.skip - (tag in self.SKIP))
        self.in_title = False
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.skip:
            self.out.append(re.sub(r"\s+", " ", data))


async def _safe_ip(host: str, port: int) -> str:
    """Resolve a host and refuse anything that is not on the public internet."""
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise Unreadable("That address could not be found. Check the link.")
    ips = [i[4][0] for i in infos]
    if not ips or not all(ipaddress.ip_address(ip.split("%")[0]).is_global for ip in ips):
        raise Unreadable("Only public web pages can be read.")
    return next((ip for ip in ips if ":" not in ip), ips[0])


async def _get(client: httpx.AsyncClient, url: str) -> tuple[str, str, bytes]:
    """Fetch one public page. Returns (final address, content type, body)."""
    for _ in range(5):
        u = urlsplit(url)
        try:
            port = u.port or (443 if u.scheme == "https" else 80)
        except ValueError:
            raise Unreadable("That does not look like a web address.")
        if u.scheme not in ("http", "https") or not u.hostname or port not in (80, 443) or u.username:
            raise Unreadable("That does not look like a web address.")
        ip = await _safe_ip(u.hostname, port)
        # connect to the address we just checked, so it cannot change underneath us
        target = u._replace(netloc=f"[{ip}]" if ":" in ip else ip, fragment="").geturl()
        req = client.build_request("GET", target, headers={
            "Host": u.hostname, "User-Agent": AGENT, "Accept": "text/html,text/plain,application/pdf"},
            extensions={"sni_hostname": u.hostname})
        try:
            r = await client.send(req, stream=True)
            try:
                if r.is_redirect:
                    url = urljoin(url, r.headers.get("location", ""))
                    continue
                if r.status_code >= 400:
                    raise Unreadable(f"That site refused the request (error {r.status_code}). Try another page.")
                body = bytearray()
                async for part in r.aiter_bytes():
                    body += part
                    if len(body) > MAX_BYTES:
                        raise Unreadable("That page is over 4 MB. Try a smaller one.")
            finally:
                await r.aclose()
        except httpx.HTTPError:
            raise Unreadable("That site did not respond. Try another page.")
        return u._replace(fragment="").geturl(), r.headers.get("content-type", ""), bytes(body)
    raise Unreadable("That link redirects too many times.")


def _parse(url: str, kind: str, body: bytes) -> _Page:
    enc = re.search(r"charset=([\w-]+)", kind)
    try:
        text = body.decode(enc.group(1) if enc else "utf-8", errors="replace")
    except LookupError:
        text = body.decode("utf-8", errors="replace")
    page = _Page()
    if "html" in kind or "<html" in text[:2000].lower():
        page.feed(text)
    else:
        page.out.append(text)
    page.title = " ".join(page.title.split()) or urlsplit(url).hostname or "Web page"
    return page


def _next_pages(url: str, links: list[str]) -> list[str]:
    """Links on the same site, nearest first: pages in the same folder, then the rest."""
    home, seen, out = urlsplit(url), {url.rstrip("/")}, []
    folder = home.path.rsplit("/", 1)[0] + "/"
    for link in links:
        try:
            u = urlsplit(urljoin(url, link))._replace(fragment="", query="")
        except ValueError:
            continue
        full = u.geturl()
        if u.scheme not in ("http", "https") or u.hostname != home.hostname or full.rstrip("/") in seen:
            continue
        if re.search(r"\.(png|jpe?g|gif|svg|webp|zip|mp4|css|js|xml|ico|docx?|xlsx?|pdf)$|/(login|signin|signup|cart|account|privacy|terms|cookie)", u.path, re.I):
            continue
        seen.add(full.rstrip("/"))
        out.append(full)
    return sorted(out, key=lambda x: not urlsplit(x).path.startswith(folder))


async def read_url(url: str, linked: bool = False) -> dict:
    """Read a page, and with `linked` up to MAX_PAGES - 1 pages it links to on the same site."""
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    async with httpx.AsyncClient(timeout=10, follow_redirects=False, trust_env=False) as client:
        url, kind, body = await _get(client, url)
        if "pdf" in kind or body[:5] == b"%PDF-":
            return await asyncio.to_thread(read_file, urlsplit(url).path.rsplit("/", 1)[-1] or "document.pdf", body)
        pages = [(url, _parse(url, kind, body))]
        if linked:
            todo = _next_pages(url, pages[0][1].links)
            if todo:
                rules = RobotFileParser()
                try:
                    _, _, txt = await _get(client, urljoin(url, "/robots.txt"))
                    rules.parse(txt.decode("utf-8", errors="replace").splitlines())
                except Unreadable:
                    rules.parse([])      # no rules published
                todo = [t for t in todo if rules.can_fetch(AGENT, t)][:MAX_PAGES - 1]

            async def one(u):
                try:
                    async with asyncio.timeout(9):
                        final, k, b = await _get(client, u)
                        return (final, _parse(final, k, b)) if "html" in k else None
                except (Unreadable, TimeoutError):
                    return None
            pages += [p for p in await asyncio.gather(*map(one, todo)) if p]
    chunks, total, cut, seen = [], 0, False, set()
    for address, page in pages:
        text = clean("".join(page.out))
        # menus and footers repeat on every page, so keep each line of text once
        lines = [l for l in text.split("\n") if len(l) < 12 or not (l in seen or seen.add(l))]
        text = "\n".join(lines)[: MAX_CHARS - total]
        if len(text) < 40:
            continue
        total += len(text)
        cut = cut or total >= MAX_CHARS
        chunks += [{"text": t, "page": None, "end": None, "ref": page.title[:80], "url": address}
                   for _, _, t in split([(0, text)], target=650)]
    if not chunks:
        raise Unreadable("No readable text found. Pages that load their text with scripts can't be read yet.")
    n = len({c["url"] for c in chunks})
    return {"name": pages[0][1].title[:120], "chunks": chunks, "pages": None, "sites": n, "cut": cut}
