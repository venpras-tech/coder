import { describe, expect, it } from "vitest";
import { choosePromptProfile, isAgentCapableLocalModel } from "./promptProfile";

describe("prompt profile", () => {
  it("defaults to compact for faster prefill", () => {
    expect(choosePromptProfile({ nParams: 1_500_000_000, availableRamGb: 64 }).tier).toBe(
      "compact",
    );
    expect(choosePromptProfile({ availableRamGb: 8 }).tier).toBe("compact");
    expect(choosePromptProfile({}).tier).toBe("compact");
  });

  it("allows full only on large models with abundant RAM", () => {
    expect(choosePromptProfile({ nParams: 13_000_000_000, availableRamGb: 32 }).tier).toBe(
      "full",
    );
    expect(choosePromptProfile({ nParams: 13_000_000_000, availableRamGb: 16 }).tier).toBe(
      "compact",
    );
  });

  it("exposes the same decision through the capability helper", () => {
    expect(isAgentCapableLocalModel(4_000_000_000, { availableRamGb: 7.8 })).toBe(false);
    expect(isAgentCapableLocalModel(13_000_000_000, { availableRamGb: 32 })).toBe(true);
  });
});