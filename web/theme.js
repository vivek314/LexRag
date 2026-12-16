// runs before the first paint, so the page never flashes the wrong theme
(() => {
  let t = null;
  try { t = localStorage.getItem("theme"); } catch {}
  document.documentElement.dataset.theme = t || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
})();
