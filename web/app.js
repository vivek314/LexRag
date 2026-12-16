import { bestSentences } from "./match.js";
import { drawPage, cancel, forget } from "./pdfpage.js";

const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const btn = (cls, text, go) => { const b = el("button", cls, text); b.type = "button"; b.onclick = go; return b; };
const log = $("log"), q = $("q"), sheet = $("sheet"), proof = $("proof"), pager = $("pager"), where = $("where");
const plural = (n, w) => `${n.toLocaleString("en-IN")} ${w}${n === 1 ? "" : "s"}`;

const LAW_PICKS = ["What is the limit for 80C now?", "How many days make me a tax resident of India?", "Can I claim rent if I don't get HRA?", "What is a SIP?", "What is the US standard deduction?"];
const SAMPLE_PICKS = ["How many days can I work from home?", "What happens to unused leave?", "Who approves a ₹40,000 laptop?", "What is the dental plan?"];
const ANY_PICKS = ["What is this document about?", "What are the main points?", "Are there any deadlines or limits?"];
const LAW_PAGES = 686;

const fresh = () => ({ turns: [], nodes: null });
const talks = { law: fresh(), own: fresh() };
let side = "law", docs = [], adding = false, busy = false, stop = null, asPage = true, shown = null, nextId = 1;

/* ---------- the evidence pane ---------- */
const pageName = s => !s.page ? s.ref : s.end > s.page ? `Pages ${s.page}–${s.end}` : `Page ${s.page}`;
function pdfFor(s, page) {
  if (s.file === "act") { const part = Math.floor((page - 1) / 8); return { key: `act${part}`, src: `/law/${part}.pdf`, page: (page - 1) % 8 + 1, label: page, total: LAW_PAGES }; }
  const d = docs[s.file]; return d?.bytes ? { key: `doc${d.id}`, src: d.bytes, page, label: page, total: d.pages } : null;
}
const canDraw = s => !!s.page && !!pdfFor(s, s.page);

function showSource(s, all, claim, openSheet) {
  shown = { s, all, claim, page: s.page, marks: bestSentences(s.text, claim || "").map(([a, b]) => s.text.slice(a, b)) };
  pager.replaceChildren(...all.map(x => { const b = btn("", x.n, () => showSource(x, all, claim, true)); b.title = x.head || `${x.doc}, ${x.ref}`; b.setAttribute("aria-label", `Passage ${x.n}`); b.setAttribute("aria-current", x.n === s.n); return b; }));
  $("view").hidden = !canDraw(s);
  if (openSheet) proof.classList.add("open");
  paint();
}

async function paint() {
  const v = shown; if (!v) return;
  const { s } = v, draw = asPage && canDraw(s);
  $("as-page").setAttribute("aria-pressed", asPage); $("as-text").setAttribute("aria-pressed", !asPage);
  where.replaceChildren(el("span", "", s.doc));
  if (draw) {
    const total = pdfFor(s, v.page).total, nav = el("span", "turn");
    const back = btn("", "‹", () => { v.page--; paint(); }), on = btn("", "›", () => { v.page++; paint(); });
    back.setAttribute("aria-label", "Previous page"); on.setAttribute("aria-label", "Next page"); back.disabled = v.page <= 1; on.disabled = v.page >= total;
    nav.append(back, el("span", "", `Page ${v.page} of ${total}`), on); where.append(nav);
    if (!sheet.querySelector(".pdf")) sheet.replaceChildren(textSheet(v));    // readable at once, while the page loads
    try {
      let r = await drawPage(sheet, pdfFor(s, v.page), v.marks, s.text);
      // a passage can start on one page and answer on the next
      if (r && !r.marked && v.marks.length && v.page === s.page && s.end > s.page && shown === v) { v.page = s.end; return paint(); }
      if (r) return;
    } catch { if (shown === v) { asPage = false; return paint(); } }
    return;
  }
  cancel();
  const right = s.url ? el("a", "", "Open page") : el("span", "", pageName(s));
  if (s.url) { right.href = s.url; right.target = "_blank"; right.rel = "noopener noreferrer"; }
  where.append(right); sheet.replaceChildren(textSheet(v)); sheet.scrollTop = 0;
  const m = sheet.querySelector("mark"); if (m && m.offsetTop > sheet.clientHeight * .6) sheet.scrollTop = m.offsetTop - 120;
}

function textSheet({ s, marks }) {
  const art = el("article", "sheet");
  if (s.head || s.url) art.append(el("h3", "", s.head || s.ref));
  if (s.kind === "outdated") art.append(el("p", "old", "This page explains the repealed 1961 law."));
  let at = 0; const spans = marks.map(m => { const a = s.text.indexOf(m); return [a, a + m.length]; });
  for (const line of s.text.split("\n")) {
    const d = el("div", "line" + (/^\((?:[a-z]|[ivx]+)\)/.test(line) ? " sub" : "")), end = at + line.length; let i = at;
    for (const [a, b] of spans) { const lo = Math.max(a, i), hi = Math.min(b, end); if (lo >= hi) continue; d.append(s.text.slice(i, lo), el("mark", "", s.text.slice(lo, hi))); i = hi; }
    d.append(s.text.slice(i, end)); art.append(d); at = end + 1;
  }
  return art;
}

/** Nothing asked yet: show a real page doing what this product does. */
function idle() {
  pager.replaceChildren(); $("view").hidden = true; shown = null; where.replaceChildren();
  if (side === "law") {
    pager.append(el("p", "lead", "The old Section 80C now lives on page 185"));
    const s = { n: 1, file: "act", doc: "Income-tax Act, 2025", page: 185, end: 185, ref: "Section 123", head: "Section 123", text: "An individual or a Hindu undivided family, shall be allowed a deduction of the whole of the amount paid or deposited in the tax year, being the aggregate of the sums enumerated in Schedule XV, as does not exceed ₹150000" };
    shown = { s, all: [s], claim: "", page: 185, marks: [s.text] }; paint(); return;
  }
  cancel();
  const b = el("div", "books");
  if (!docs.length) b.append(el("p", "", "Add a document and the page behind each answer opens here."));
  docs.forEach((d, i) => {
    const k = el("div", "book"); k.append(el("b", "", d.name), el("span", "", info(d)));
    k.append(btn("plain", "Remove", () => { if (busy) return; forget(`doc${d.id}`); docs.splice(i, 1); talks.own = fresh(); log.replaceChildren(); go("own"); })); b.append(k);
  });
  if (docs.length && docs.length < 5) b.append(btn("more", "Add another document", () => { adding = true; go("own"); }));
  sheet.replaceChildren(b);
}
const info = d => d.pages ? plural(d.pages, "page") : d.sites > 1 ? `${d.sites} web pages` : plural(d.chunks.length, "passage");

/* ---------- answers ---------- */
function drawAnswer(box, text, src) {
  box.replaceChildren(); let ul = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim(); if (!line) { ul = null; continue; }
    const bullet = /^(?:[-*•]|\d+[.)])\s+(.*)/.exec(line); let host;
    if (bullet) { if (!ul) { ul = el("ul"); box.append(ul); } host = el("li"); ul.append(host); } else { ul = null; host = el("p"); box.append(host); }
    const body = (bullet ? bullet[1] : line).replace(/^#+\s*/, "").replace(/【(\d+)[^】]*】/g, "[$1]").replace(/\[(\d+(?:\s*,\s*\d+)+)\]/g, (_, l) => l.split(",").map(n => `[${n.trim()}]`).join(""));
    const whole = body.replace(/\[\d+\]|\*\*/g, ""); let since = "", claim = whole, bold = false;
    for (const part of body.split(/(\*\*|\[\d+\])/)) {
      if (part === "**") { bold = !bold; continue; }
      const c = /^\[(\d+)\]$/.exec(part);
      if (c) {
        if (since.trim().length > 24) claim = since; since = "";
        const s = src.find(x => x.n === +c[1]); if (!s) continue; const mine = claim;
        const b = btn("cite", s.n, () => { document.querySelectorAll(".cite.on").forEach(x => x.classList.remove("on")); b.classList.add("on"); showSource(s, src, mine, true); });
        b.title = s.head || `${s.doc}, ${s.ref}`; b.setAttribute("aria-label", `Show passage ${s.n}`); host.append(b);
      } else if (part) { since += part; host.append(bold ? el("strong", "", part) : part); }
    }
  }
}
function details(src, e, answer) {
  const d = el("details", "trace"); d.append(el("summary", "", "How it found this"));
  const t = el("table"), h = el("tr"); for (const x of ["Passage", "Same words", "Same meaning", "Used"]) h.append(el("th", "", x)); const head = el("thead"); head.append(h); const body = el("tbody"); t.append(head, body);
  for (const s of src) {
    const r = el("tr"), name = el("td"); name.append(btn("plain", s.page && s.head ? `${s.head.split(".")[0].split(" (")[0]}, p. ${s.page}` : `${s.ref}`, () => showSource(s, src, answer, true))); r.append(name);
    for (const v of [s.words, s.meaning]) { const c = el("td"), m = el("i", "bar"); m.style.setProperty("--v", Math.min(1, v)); m.title = `${Math.round(v * 100)}%`; c.append(m); r.append(c); }
    r.append(el("td", "", answer.includes(`[${s.n}]`) ? "Yes" : "")); body.append(r);
  }
  d.append(el("p", "", `Searched ${plural(e.searched, "passage")} in ${e.searchMs < 1 ? "under 1" : e.searchMs} ms. Answer written by ${e.model ? e.model.split("/").pop() : "the AI model"} in ${(e.ms / 1000).toFixed(1)} seconds.`), t);
  return d;
}
const picks = items => { const w = el("div", "picks"); for (const t of items) w.append(btn("pick", t, () => ask(t))); return w; };

function welcome() {
  const b = el("div", "bot hello");
  if (side === "law") b.append(el("p", "", "Pick a question, or type your own."), picks(LAW_PICKS));
  else {
    const d = docs.at(-1), cut = docs.some(x => x.cut);
    b.append(el("p", "", docs.length > 1 ? `I've read ${docs.length} documents. Ask about any of them.` : `I've read ${d.name} (${info(d)}). What would you like to know?`));
    if (cut) b.append(el("p", "fine", "One document is long, so this demo read only the first part of it."));
    b.append(picks(d.sample ? SAMPLE_PICKS : d.openers?.length ? d.openers : ANY_PICKS));
  }
  log.replaceChildren(b);
}
const nearEnd = () => log.scrollHeight - log.scrollTop - log.clientHeight < 100;
const toEnd = () => { log.scrollTop = log.scrollHeight; };
function setBusy(on) { busy = on; $("send").textContent = on ? "Stop" : "Ask"; $("send").classList.toggle("stop", on); }

async function ask(text) {
  text = text.trim(); if (!text || busy || (side === "own" && !docs.length)) return;
  const here = side, talk = talks[here], live = () => here === side && talk === talks[here];
  setBusy(true); q.value = ""; grow();
  if (!talk.turns.length) log.replaceChildren();
  log.querySelectorAll(".picks").forEach(p => p.remove());
  log.append(el("div", "me", text));
  const bot = el("div", "bot"), wait = el("div", "wait", here === "law" ? "Searching 756 pages" : "Searching your documents"), body = el("div", "answer");
  bot.append(wait, body); log.append(bot); toEnd(); tools();
  let answer = "", src = [], found = {}, refused = false, opened = false, next = [];
  const say = msg => { wait.remove(); body.append(el("p", "", msg)); };
  const openFirst = () => { const b = body.querySelector(".cite"); if (!b || opened || !live()) return; opened = true; const was = proof.classList.contains("open"); b.click(); if (!was) proof.classList.remove("open"); };
  const handle = e => {
    const stick = nearEnd();
    if (e.t === "note") { const n = el("div", "was"); n.append(el("s", "", e.old), el("b", "", e.new), el("span", "", "The old number is from the repealed 1961 law")); bot.prepend(n); }
    else if (e.t === "sources") { src = e.items; found = { searched: e.searched, searchMs: e.ms }; wait.textContent = `Reading the best ${plural(src.length, "passage")}`; }
    else if (e.t === "text") { wait.remove(); answer += e.v; drawAnswer(body, answer, src); opened && live() ? body.querySelector(".cite")?.classList.add("on") : openFirst(); }
    else if (e.t === "next") next = e.items;
    else if (e.t === "refused") {
      refused = true; say(here === "law" ? "That isn't in these documents, so I won't guess." : `I couldn't find that in your ${docs.length > 1 ? "documents" : "document"}, so I won't guess.`);
      if (here === "law") { body.append(el("p", "", "I can help with India's Income-tax Act, 2025 and the basics of saving and investing.")); next = LAW_PICKS.filter(p => p !== text && !p.includes("US ")).slice(0, 2); }
    } else if (e.t === "passages_only") {
      refused = true; say("The AI writer is busy right now. These passages match your question best:");
      const w = el("div", "links"); for (const s of src.slice(0, 3)) w.append(btn("pick", s.head || `${s.doc}, ${s.ref}`, () => showSource(s, src, text, true)));
      body.append(w, btn("plain", "Ask again", () => ask(text))); if (live() && src[0]) showSource(src[0], src, text, false);
    } else if (e.t === "error") say(e.v);
    else if (e.t === "done") {
      if (answer && !refused && src.length) {
        openFirst(); const row = el("div", "row"), copy = btn("plain", "Copy", async () => { try { await navigator.clipboard.writeText(plain(answer, src)); copy.textContent = "Copied"; } catch { copy.textContent = "Copying is blocked here"; } setTimeout(() => copy.textContent = "Copy", 1800); });
        row.append(copy); bot.append(row, details(src, { ...found, ...e }, answer));
      }
      if (next.length) { const p = picks(next); p.classList.add("next"); bot.append(p); }
    }
    if (stick) toEnd();
  };
  stop = new AbortController();
  try {
    const r = await fetch("/api/ask", { method: "POST", signal: stop.signal, headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text, history: talk.turns.slice(-6).map(({ role, content }) => ({ role, content })), docs: here === "own" ? docs.map(d => ({ name: d.name, chunks: d.chunks })) : null }) });
    if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error || "The server didn't answer. Try again in a moment."); }
    const read = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "";
    for (;;) { const { done, value } = await read.read(); if (done) break; buf += value; const ls = buf.split("\n"); buf = ls.pop(); for (const l of ls) if (l) handle(JSON.parse(l)); }
    if (buf.trim()) handle(JSON.parse(buf));
  } catch (e) {
    if (e.name === "AbortError") { if (!answer) say("Stopped."); } else say(e instanceof TypeError ? "The connection dropped. Check your internet, then ask again." : e.message);
  }
  wait.remove();
  if (answer || refused) talk.turns.push({ role: "user", content: text }, { role: "assistant", content: refused ? "That is not in the documents." : answer, src });
  setBusy(false); tools(); if (matchMedia("(hover:hover)").matches) q.focus({ preventScroll: true });
}
const plain = (a, src) => a.replace(/\*\*/g, "").replace(/\s*\[\d+\]/g, "").trim() + "\n\nSources: " + [...new Set(src.filter(s => a.includes(`[${s.n}]`)).map(s => s.url || `${s.doc}, ${s.page && s.ref.startsWith("Page") ? "" : s.ref + ", "}${pageName(s).toLowerCase()}`))].join("; ");

/* ---------- switching sides, adding documents ---------- */
function tools() { const has = log.querySelector(".me") && !$("log").hidden; $("save").hidden = !has; $("clear").hidden = !has; }
function go(to) {
  if (busy) stop?.abort();
  if (to !== side) { talks[side].nodes = [...log.childNodes]; side = to; log.replaceChildren(); }
  $("tab-law").setAttribute("aria-pressed", side === "law"); $("tab-own").setAttribute("aria-pressed", side === "own");
  const adder = side === "own" && (!docs.length || adding), t = talks[side];
  $("adder").hidden = !adder; log.hidden = adder; $("ask").hidden = adder; $("back").hidden = !docs.length;
  if (!adder) { if (t.nodes?.length) log.replaceChildren(...t.nodes); else if (!log.querySelector(".me")) welcome(); if (t.nodes) toEnd(); t.nodes = null; }
  $("own-name").textContent = docs.length > 1 ? `${docs.length} documents` : docs[0]?.name || "Your documents";
  $("own-info").textContent = docs.length === 1 ? info(docs[0]) : docs.length ? "Asked together" : "PDF, DOCX, TXT or website";
  q.placeholder = side === "law" ? "Ask a tax or investing question" : "Ask about your documents";
  idle(); tools();
}
$("tab-law").onclick = () => go("law");
$("tab-own").onclick = () => { adding = false; go("own"); };
$("back").onclick = () => { adding = false; go("own"); };
$("clear").onclick = () => { if (busy) stop?.abort(); talks[side] = fresh(); log.replaceChildren(); go(side); };
$("save").onclick = () => {
  const lines = talks[side].turns.map(t => t.role === "user" ? `## ${t.content}\n` : `${t.src?.length && t.content.includes("[") ? plain(t.content, t.src) : t.content}\n`);
  const a = el("a"); a.href = URL.createObjectURL(new Blob([`# LexRAG chat\n\n${lines.join("\n")}`], { type: "text/markdown" })); a.download = "lexrag-chat.md"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
};

const status = (msg, bad) => { const s = $("add-status"); s.textContent = msg; s.className = "status" + (bad ? " bad" : ""); };
const size = () => docs.reduce((n, d) => n + d.chunks.reduce((m, c) => m + c.text.length, 0), 0);
async function add(label, send, more = {}) {
  if (docs.length >= 5) return status("Five documents is the limit. Remove one first.", true), false;
  status(`Reading ${label}…`);
  try {
    const r = await send(), j = await r.json().catch(() => ({}));
    if (!r.ok || !j.chunks) throw new Error(j.error || (r.status === 413 ? `${label} is over 4 MB. Try a smaller one.` : `${label} couldn't be read. Try another one.`));
    if (size() + j.chunks.reduce((m, c) => m + c.text.length, 0) > 850000) throw new Error("That's more text than this demo can hold. Remove a document first.");
    const d = { ...j, ...more, id: nextId++ }; docs.push(d); talks.own = fresh(); return d;
  } catch (e) { status(e instanceof TypeError ? "The connection dropped. Try again." : e.message, true); return false; }
}
async function addFiles(files, sample) {
  if (addFiles.busy || !files.length) return; addFiles.busy = true; let last = null, failed = false;
  for (const f of files) {
    if (!/\.(pdf|docx|txt|md)$/i.test(f.name)) { status(`${f.name} can't be read. Use PDF, DOCX or TXT.`, true); failed = true; continue; }
    if (f.size > 4e6) { status(`${f.name} is over 4 MB. Try a smaller one.`, true); failed = true; continue; }
    const body = new FormData(); body.append("file", f);
    const d = await add(f.name, () => fetch("/api/file", { method: "POST", body }), { sample, bytes: /\.pdf$/i.test(f.name) ? await f.arrayBuffer() : null });
    if (d) last = d; else failed = true;
  }
  addFiles.busy = false; if (last) ready(last, failed);
}
function ready(d, keepOpen) {
  if (!keepOpen) { status(""); adding = false; } else adding = true;
  side === "own" ? (log.replaceChildren(), go("own")) : go("own");
  if (d.sample) return;
  fetch("/api/openers", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ doc: { name: d.name, chunks: d.chunks } }) })
    .then(r => r.json()).then(j => { if (j.questions?.length) { d.openers = j.questions; if (side === "own" && docs.at(-1) === d && log.querySelector(".hello")) welcome(); } }).catch(() => {});
}
$("file").onchange = e => { const f = [...e.target.files]; e.target.value = ""; addFiles(f); };
const drop = $("drop");
for (const t of ["dragenter", "dragover"]) drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); });
for (const t of ["dragleave", "drop"]) drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("over"); });
drop.addEventListener("drop", e => addFiles([...e.dataTransfer.files]));
$("link").onsubmit = async e => {
  e.preventDefault(); const u = $("url").value.trim(); if (!u) return status("Paste a web address first.", true); if (addFiles.busy) return; addFiles.busy = true;
  const d = await add("the site", () => fetch("/api/url", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url: u, linked: $("linked").checked }) }));
  addFiles.busy = false; if (d) { $("url").value = ""; ready(d); }
};
$("sample").onclick = async () => { try { const r = await fetch("/sample-handbook.pdf"); if (!r.ok) throw 0; await addFiles([new File([await r.blob()], "Sample staff handbook.pdf")], true); } catch { status("The sample couldn't be loaded. Try again.", true); } };
$("try-own").onclick = () => { adding = !docs.length; go("own"); document.querySelector(".desk").scrollIntoView({ block: "center" }); };

/* ---------- small things ---------- */
$("as-page").onclick = () => { asPage = true; paint(); };
$("as-text").onclick = () => { asPage = false; paint(); };
$("theme").onclick = () => { const r = document.documentElement, t = r.dataset.theme === "dark" ? "light" : "dark"; const set = () => { r.dataset.theme = t; }; document.startViewTransition ? document.startViewTransition(set) : set(); try { localStorage.setItem("theme", t); } catch {} };
function grow() { q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight + 3, 130) + "px"; }
q.addEventListener("input", grow);
q.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) ask(q.value); } });
$("ask").onsubmit = e => { e.preventDefault(); busy ? stop?.abort() : ask(q.value); };
$("close").onclick = () => proof.classList.remove("open");
addEventListener("keydown", e => { if (e.key === "Escape") proof.classList.remove("open"); else if (e.key === "/" && !/INPUT|TEXTAREA/.test(document.activeElement.tagName) && !$("ask").hidden) { e.preventDefault(); q.focus(); } });
let wide = innerWidth, timer; addEventListener("resize", () => { if (innerWidth === wide) return; wide = innerWidth; clearTimeout(timer); timer = setTimeout(() => shown && paint(), 180); });
go("law");
