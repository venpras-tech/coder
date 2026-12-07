export const DARK_THEMES = new Set(["dark", "midnight", "ocean", "forest"]);

/** Map retired theme ids onto a supported one. Keeps a stale saved value
 * from leaving the UI with no palette selected. */
export function normalizeTheme(theme: string): string {
  return theme === "postman" ? "light" : theme;
}

/**
 * Apply a theme id to the document root. `system` resolves to the OS
 * preference. Kept framework-free so it can run before React mounts and
 * avoid a flash of the light palette.
 */
export function applyTheme(theme: string) {
  const root = document.documentElement;
  root.classList.remove("theme-dark", "theme-contrast");
  let effective = normalizeTheme(theme);
  if (theme === "system") {
    effective = window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }
  root.setAttribute("data-theme", effective);
  if (effective === "high-contrast") {
    root.classList.add("theme-contrast");
  } else if (DARK_THEMES.has(effective)) {
    root.classList.add("theme-dark");
  }
}
