// Numbers every visual line in the margin, like a printed transcript. A wrapped row gets one
// number per line it occupies.
export function numberLines(root) {
  const rows = [...root.querySelectorAll(".l")];
  function update() {
    const step = parseFloat(getComputedStyle(document.body).lineHeight);
    let n = 0;
    const texts = rows.map((r) => {
      const lines = Math.max(1, Math.round(r.offsetHeight / step));
      return Array.from({ length: lines }, () => ++n).join("\n");
    });
    rows.forEach((r, i) => { r.dataset.ln = texts[i]; });
  }
  let queued = 0;
  const observer = new ResizeObserver(() => {
    cancelAnimationFrame(queued);
    queued = requestAnimationFrame(update);
  });
  rows.forEach((r) => observer.observe(r));
  update();
}
