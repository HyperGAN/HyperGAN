// Apply the saved theme before first paint on both viewer pages.
(() => {
  const root = document.documentElement;
  const key = "hypergan.viewer.theme";
  const apply = (theme) => {
    root.dataset.brandTheme = theme;
    document.querySelector('meta[name="theme-color"]').content =
      getComputedStyle(root).getPropertyValue("--brand-ui-bg").trim();
  };
  let saved;
  try { saved = localStorage.getItem(key); } catch { /* Storage may be disabled. */ }
  apply(saved === "light" ? "light" : "dark");

  document.addEventListener("DOMContentLoaded", () => {
    const toggle = document.getElementById("theme-toggle");
    const syncLabel = () => {
      const next = root.dataset.brandTheme === "dark" ? "light" : "dark";
      toggle.title = `Switch to ${next} theme`;
      toggle.setAttribute("aria-label", toggle.title);
    };
    syncLabel();
    toggle.hidden = false;
    toggle.addEventListener("click", () => {
      apply(root.dataset.brandTheme === "dark" ? "light" : "dark");
      syncLabel();
      try { localStorage.setItem(key, root.dataset.brandTheme); } catch { /* In-memory only. */ }
      window.dispatchEvent(new Event("viewer-theme-change"));
    });
  });
})();
