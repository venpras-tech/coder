import { describe, expect, it } from "vitest";
import { appendCancelledNote, isCancelledDone } from "./cancellation";

describe("appendCancelledNote", () => {
  it("marks an empty cancelled turn", () => {
    expect(appendCancelledNote("")).toBe("*User cancelled.*");
  });

  it("keeps partial output and adds the note below it", () => {
    expect(appendCancelledNote("half an answer")).toBe(
      "half an answer\n\n*User cancelled.*",
    );
  });

  it("does not duplicate the note when both abort events arrive", () => {
    const once = appendCancelledNote("half an answer");
    expect(appendCancelledNote(once)).toBe(once);
  });
});

describe("isCancelledDone", () => {
  it("recognises both backend cancellation spellings", () => {
    expect(isCancelledDone({ stopReason: "cancelled" })).toBe(true);
    expect(isCancelledDone({ outcome: "interrupted" })).toBe(true);
  });

  it("keeps a normal finish unchanged", () => {
    expect(isCancelledDone({ stopReason: "eos", outcome: "complete" })).toBe(false);
  });
});
