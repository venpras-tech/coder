import { describe, expect, it } from "vitest";
import {
  DEFAULT_UI_FONT,
  UI_FONT_OPTIONS,
  UI_FONT_SIZE_DEFAULT,
  UI_FONT_SIZE_MAX,
  UI_FONT_SIZE_MIN,
  ZOOM_MAX,
  ZOOM_MIN,
  clampFontSize,
  clampZoom,
  fontStackFor,
} from "./appearance";

describe("appearance helpers", () => {
  it("clamps font sizes into the supported range and rounds decimals", () => {
    expect(clampFontSize(UI_FONT_SIZE_MIN - 4)).toBe(UI_FONT_SIZE_MIN);
    expect(clampFontSize(UI_FONT_SIZE_MAX + 4)).toBe(UI_FONT_SIZE_MAX);
    expect(clampFontSize(14.4)).toBe(14);
    expect(clampFontSize(Number.NaN)).toBe(UI_FONT_SIZE_DEFAULT);
  });

  it("clamps and rounds zoom levels to two decimals", () => {
    expect(clampZoom(ZOOM_MIN - 0.5)).toBe(ZOOM_MIN);
    expect(clampZoom(ZOOM_MAX + 0.5)).toBe(ZOOM_MAX);
    expect(clampZoom(0.7 + 0.1)).toBe(0.8);
    expect(clampZoom(0)).toBe(1);
    expect(clampZoom(Number.NaN)).toBe(1);
  });

  it("resolves known fonts and falls back to the default stack", () => {
    for (const option of UI_FONT_OPTIONS) {
      expect(fontStackFor(option.id)).toBe(option.stack);
    }
    expect(fontStackFor("missing-font")).toBe(fontStackFor(DEFAULT_UI_FONT));
  });

  it("exposes a valid default font with unique ids", () => {
    const ids = UI_FONT_OPTIONS.map((option) => option.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids).toContain(DEFAULT_UI_FONT);
    for (const option of UI_FONT_OPTIONS) {
      expect(option.stack.length).toBeGreaterThan(0);
    }
  });
});
