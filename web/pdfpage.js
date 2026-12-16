// Draws one page of a PDF and lays a highlighter over the sentences that matter.
let lib;
const docs = new Map();
const engine = () => lib ??= import("/vendor/pdf.min.mjs").then(m => { m.GlobalWorkerOptions.workerSrc = "/vendor/pdf.worker.min.mjs"; return m; });

async function open(key, src) {
  if (!docs.has(key)) {
    const extra = { standardFontDataUrl: "/vendor/fonts/", wasmUrl: "/vendor/wasm/", isEvalSupported: false };
    docs.set(key, engine().then(m => m.getDocument(src instanceof ArrayBuffer ? { data: src.slice(0), ...extra } : { url: src, disableRange: true, ...extra }).promise));
    docs.get(key).catch(() => docs.delete(key));
    if (docs.size > 14) { const old = docs.keys().next().value; docs.get(old).then(d => d.destroy?.(), () => {}); docs.delete(old); }
  }
  return docs.get(key);
}
export const forget = key => docs.delete(key);

// text with spaces, hyphens and symbols removed, plus a map back to where each letter sits on the page
function letters(items) {
  let s = ""; const at = [];
  items.forEach((it, i) => { const str = it.str || ""; for (let c = 0; c < str.length; c++) if (/[\p{L}\p{N}]/u.test(str[c])) { s += str[c].toLowerCase(); at.push([i, c]); } });
  return { s, at };
}
const squash = t => (t.toLowerCase().match(/[\p{L}\p{N}]/gu) || []).join("");
function locate(page, text) {
  const t = squash(text); if (t.length < 6) return null;
  let i = page.indexOf(t); if (i >= 0) return [i, i + t.length];
  // the sentence may start or end on the neighbouring page
  for (let n = Math.floor(t.length * .9); n >= 24; n = Math.floor(n * .85)) {
    if ((i = page.indexOf(t.slice(0, n))) >= 0) return [i, i + n];
    if ((i = page.indexOf(t.slice(-n))) >= 0) return [i, i + n];
  }
  return null;
}
const ruler = document.createElement("canvas").getContext("2d");
/** How far along a piece of text a letter sits, from 0 to 1. Letters differ in width, so measure them. */
function along(it, c, styles) {
  const family = styles?.[it.fontName]?.fontFamily || "serif"; ruler.font = `40px ${family}`;
  const all = ruler.measureText(it.str).width; return all ? ruler.measureText(it.str.slice(0, c)).width / all : 0;
}
function lines(range, at, items, vp, styles) {
  const rows = [];
  for (let k = range[0]; k < range[1];) {
    const i = at[k][0]; let e = k; while (e + 1 < range[1] && at[e + 1][0] === i) e++;
    const it = items[i], [, , , , x, y] = it.transform, h = it.height || Math.hypot(it.transform[2], it.transform[3]);
    const a = x + it.width * along(it, at[k][1], styles), b = x + it.width * along(it, at[e][1] + 1, styles);
    const T = vp.transform, map = (px, py) => [T[0] * px + T[2] * py + T[4], T[1] * px + T[3] * py + T[5]];
    const [x1, y1] = map(a, y - h * .24), [x2, y2] = map(b, y + h * .86), r = { l: Math.min(x1, x2), r: Math.max(x1, x2), t: Math.min(y1, y2), b: Math.max(y1, y2) }, last = rows.at(-1);
    if (last && Math.abs(last.t - r.t) < (r.b - r.t) * .6) { last.l = Math.min(last.l, r.l); last.r = Math.max(last.r, r.r); last.b = Math.max(last.b, r.b); }
    else rows.push(r);
    k = e + 1;
  }
  return rows;
}

let turn = 0;
/** source: {key, src, page}. marks and passage are plain text. Returns {pages, marked} or null if a newer call took over. */
export async function drawPage(box, source, marks, passage) {
  const mine = ++turn, doc = await open(source.key, source.src);
  if (mine !== turn) return null;
  const page = await doc.getPage(source.page);
  const content = await page.getTextContent(), items = content.items.filter(i => i.str !== undefined);
  const width = Math.min(box.clientWidth, 860), base = page.getViewport({ scale: 1 }), dpr = Math.min(devicePixelRatio || 1, 2);
  // trim wide margins, so the words are as large as the space allows
  const xs = items.filter(i => i.str.trim() && !i.transform[1]).flatMap(i => [i.transform[4] - base.viewBox[0], i.transform[4] - base.viewBox[0] + i.width]);
  const pad = base.width * .045, l = xs.length && !page.rotate ? Math.max(0, Math.min(...xs) - pad) : 0, r = xs.length && !page.rotate ? Math.min(base.width, Math.max(...xs) + pad) : base.width;
  const zoom = Math.min(1.3, base.width / Math.max(r - l, 1)), scale = width * zoom / base.width, shift = zoom > 1 ? Math.min(l / base.width * 100 * zoom, (zoom - 1) * 100) : 0;
  const vp = page.getViewport({ scale }), canvas = document.createElement("canvas");
  canvas.width = Math.round(vp.width * dpr); canvas.height = Math.round(vp.height * dpr);
  await page.render({ canvas, canvasContext: canvas.getContext("2d"), viewport: page.getViewport({ scale: scale * dpr }) }).promise;
  if (mine !== turn) return null;
  const crop = document.createElement("div"), sheet = document.createElement("div"); crop.className = "crop"; crop.append(sheet);
  sheet.className = "pdf"; Object.assign(sheet.style, { aspectRatio: `${vp.width} / ${vp.height}`, width: `${zoom * 100}%`, marginLeft: `${-shift}%` });
  canvas.setAttribute("role", "img"); sheet.append(canvas);
  const { s, at } = letters(items);
  const put = (cls, r) => { const d = document.createElement("i"); d.className = cls; Object.assign(d.style, { left: `${r.l / vp.width * 100}%`, top: `${r.t / vp.height * 100}%`, width: `${(r.r - r.l) / vp.width * 100}%`, height: `${(r.b - r.t) / vp.height * 100}%` }); sheet.append(d); return d; };
  if (passage) {
    const p = locate(s, passage);
    if (p) { const rows = lines(p, at, items, vp, content.styles), t = Math.min(...rows.map(r => r.t)), b = Math.max(...rows.map(r => r.b)), l = Math.min(...rows.map(r => r.l)); put("edge", { l: l - vp.width * .022, r: l - vp.width * .017, t, b }); }
  }
  let n = 0, first = null;
  for (const m of marks) { const p = locate(s, m); if (p) for (const r of lines(p, at, items, vp, content.styles)) { const d = put("hl", { l: r.l - 2, r: r.r + 2, t: r.t, b: r.b }); d.style.animationDelay = `${120 + n++ * 130}ms`; first ??= r; } }
  canvas.setAttribute("aria-label", `Page ${source.label ?? source.page}. ${n ? "Highlighted: " + marks.join(" ") : ""}`.slice(0, 600));
  box.replaceChildren(crop);
  box.scrollTop = first ? Math.max(0, first.t - box.clientHeight * .3) : 0;
  return { pages: doc.numPages, marked: n > 0 };
}
export const cancel = () => { turn++; };
