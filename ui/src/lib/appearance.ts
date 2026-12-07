import { isTauriRuntime } from "./ipc";

/** Persisted appearance preferences. Kept framework-free so they can be
 * applied before React mounts (no flash of the wrong font/size/zoom). */
export const UI_FONT_KEY = "ai-editor.uiFont";
export const UI_FONT_SIZE_KEY = "ai-editor.uiFontSize";
export const CTRL_WHEEL_ZOOM_KEY = "ai-editor.ctrlWheelZoom";
export const ZOOM_KEY = "ai-editor.zoom";

export type UiFontOption = {
  id: string;
  label: string;
  stack: string;
};

/** Bundled fonts first, then platform fallbacks. Plus Jakarta Sans is the
 * app's original UI face; Inter stays crisp at small sizes as an alternative. */
export const UI_FONT_OPTIONS: UiFontOption[] = [
  {
    id: "inter",
    label: "Inter",
    stack:
      '"Inter Variable", "Inter", "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, sans-serif',
  },
  {
    id: "jakarta",
    label: "Plus Jakarta Sans",
    stack:
      '"Plus Jakarta Sans Variable", "Plus Jakarta Sans", "Inter Variable", "Inter", "Segoe UI", system-ui, sans-serif',
  },
  {
    id: "system",
    label: "System UI",
    stack:
      'system-ui, -apple-system, "Segoe UI Variable Text", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
  },
  {
    id: "segoe",
    label: "Segoe UI",
    stack: '"Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, sans-serif',
  },
  {
    id: "roboto",
    label: "Roboto",
    stack: '"Roboto", "Segoe UI", system-ui, sans-serif',
  },
  {
    id: "arial",
    label: "Arial",
    stack: 'Arial, "Helvetica Neue", Helvetica, sans-serif',
  },
  {
    id: "georgia",
    label: "Georgia (serif)",
    stack: 'Georgia, "Times New Roman", serif',
  },
];

export const DEFAULT_UI_FONT = "jakarta";
export const UI_FONT_SIZE_MIN = 12;
export const UI_FONT_SIZE_MAX = 20;
export const UI_FONT_SIZE_DEFAULT = 16;
export const UI_FONT_SIZE_OPTIONS = [12, 13, 14, 15, 16, 17, 18, 19, 20];

export const ZOOM_MIN = 0.6;
export const ZOOM_MAX = 1.6;
export const ZOOM_STEP = 0.1;
export const ZOOM_DEFAULT = 1;

export function clampFontSize(value: number): number {
  if (!Number.isFinite(value)) return UI_FONT_SIZE_DEFAULT;
  return Math.min(UI_FONT_SIZE_MAX, Math.max(UI_FONT_SIZE_MIN, Math.round(value)));
}

export function clampZoom(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return ZOOM_DEFAULT;
  return Math.round(Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, value)) * 100) / 100;
}

export function fontStackFor(id: string): string {
  return (
    UI_FONT_OPTIONS.find((option) => option.id === id)?.stack ??
    UI_FONT_OPTIONS.find((option) => option.id === DEFAULT_UI_FONT)?.stack ??
    UI_FONT_OPTIONS[0].stack
  );
}

/** Apply the selected UI font through the root CSS variable so every
 * `var(--font-ui)` and inherited control picks it up. */
export function applyUiFont(id: string): void {
  document.documentElement.style.setProperty("--font-ui", fontStackFor(id));
}

/** Apply the base UI size. Most of the app uses rem units, so setting the
 * document root size scales the whole interface proportionally. */
export function applyUiFontSize(size: number): void {
  document.documentElement.style.setProperty("--ui-font-size", `${clampFontSize(size)}px`);
}

/**
 * Zoom the webview. Tauri's native webview zoom reflows the page exactly like
 * browser zoom; in a plain browser (or if the native call is unavailable) we
 * fall back to CSS zoom so previews still respond.
 */
export async function applyUiZoom(scale: number): Promise<void> {
  const value = clampZoom(scale);
  if (isTauriRuntime()) {
    try {
      const { getCurrentWebview } = await import("@tauri-apps/api/webview");
      await getCurrentWebview().setZoom(value);
      document.documentElement.style.removeProperty("zoom");
      return;
    } catch {
      // Missing permission or an unsupported platform - use the CSS fallback.
    }
  }
  document.documentElement.style.setProperty("zoom", String(value));
}

function readString(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function readUiFont(): string {
  const saved = readString(UI_FONT_KEY);
  return saved && UI_FONT_OPTIONS.some((option) => option.id === saved)
    ? saved
    : DEFAULT_UI_FONT;
}

export function readUiFontSize(): number {
  const saved = Number(readString(UI_FONT_SIZE_KEY));
  return Number.isFinite(saved) && saved > 0 ? clampFontSize(saved) : UI_FONT_SIZE_DEFAULT;
}

export function readZoom(): number {
  const saved = Number(readString(ZOOM_KEY));
  return Number.isFinite(saved) && saved > 0 ? clampZoom(saved) : ZOOM_DEFAULT;
}

export function readCtrlWheelZoom(): boolean {
  return readString(CTRL_WHEEL_ZOOM_KEY) !== "false";
}

export function storeString(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Storage unavailable - settings still apply for this session.
  }
}
