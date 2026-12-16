// Light paper by default; the choice is remembered.
export function setupTheme(button) {
  const root = document.documentElement;
  const label = () => {
    button.textContent = root.dataset.theme === "dark" ? "[LIGHT MODE]" : "[DARK MODE]";
  };
  button.onclick = () => {
    if (root.dataset.theme === "dark") delete root.dataset.theme;
    else root.dataset.theme = "dark";
    try { localStorage.theme = root.dataset.theme ?? "light"; } catch { /* storage blocked */ }
    label();
  };
  label();
}
