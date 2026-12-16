// Finds the sentence in a passage that backs up a claim in the answer.
const STOP = new Set("the and for that this with from are was not you your any has have its into under which such shall may been being than then they there their will can section act page also only more most".split(" "));
const UNITS = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, twelve: 12, fifteen: 15, twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 };
const WORDS = Object.keys(UNITS).join("|");

// "one hundred and eighty-two" -> 182, so the Act's wording can match an answer's digits
const digits = s => s.replace(new RegExp(`\\b(${WORDS})(?: hundred(?: and)?)?(?:[ -](?:${WORDS}))*\\b`, "g"), m => {
  let n = 0, big = 0;
  for (const w of m.split(/[ -]/)) if (w === "hundred") { big = n * 100; n = 0; } else if (UNITS[w]) n += UNITS[w];
  return `${m} ${big + n}`;
});
export const bag = s => new Set((digits(s.toLowerCase().replace(/(\d),(?=\d)/g, "$1")).match(/[a-z]{3,}|\d+/g) || []).filter(w => !STOP.has(w)).map(w => w.replace(/(ies|s)$/, "")));

export function bestSentences(text, claim) {
  const want = bag(claim);
  if (!want.size) return [];
  const parts = []; let from = 0;
  for (const m of text.matchAll(/[.;?:—](?=\s+[(A-Z“"₹\d])\s+|\n/g)) { parts.push([from, m.index + 1]); from = m.index + m[0].length; }
  parts.push([from, text.length]);
  const scored = parts.map(p => {
    const have = bag(text.slice(...p)); let n = 0;
    for (const w of want) if (have.has(w)) n += /\d/.test(w) ? 2.5 : 1;
    return { p, n, size: have.size, s: n / Math.sqrt(have.size + 5) };
  }).filter(x => x.size > 3 && x.n >= 2).sort((a, b) => b.s - a.s);
  return scored.filter((x, i) => i === 0 || (i === 1 && x.s > scored[0].s * .85)).map(x => x.p).sort((a, b) => a[0] - b[0]);
}
