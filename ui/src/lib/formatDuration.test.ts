import { describe, expect, it } from "vitest";
import { formatDurationHMS } from "./formatDuration";

describe("formatDurationHMS", () => {
  it("pads seconds, minutes and hours", () => {
    expect(formatDurationHMS(0)).toBe("00:00:00");
    expect(formatDurationHMS(999)).toBe("00:00:00");
    expect(formatDurationHMS(1500)).toBe("00:00:01");
    expect(formatDurationHMS(65_000)).toBe("00:01:05");
    expect(formatDurationHMS(3_661_000)).toBe("01:01:01");
  });

  it("handles missing and invalid values", () => {
    expect(formatDurationHMS(undefined)).toBe("00:00:00");
    expect(formatDurationHMS(null)).toBe("00:00:00");
    expect(formatDurationHMS(-1)).toBe("00:00:00");
    expect(formatDurationHMS(Number.NaN)).toBe("00:00:00");
  });
});
