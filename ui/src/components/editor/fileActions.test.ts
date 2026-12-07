import { describe, expect, it } from "vitest";
import { parentOf, relativeTo } from "./FileContextMenu";

describe("explorer file actions", () => {
  it("makes workspace paths relative without leaking the root", () => {
    expect(relativeTo("D:/ai/src", "D:\\ai\\src\\main.rs")).toBe("main.rs");
    expect(relativeTo("D:/ai/src", "D:/ai/src/deep/a.rs")).toBe("deep/a.rs");
  });

  it("returns null for the root itself and paths outside it", () => {
    expect(relativeTo("D:/ai/src", "D:/ai/src")).toBeNull();
    expect(relativeTo("D:/ai/src", "D:/ai/other/a.rs")).toBeNull();
  });

  it("finds the containing folder for new files and paste targets", () => {
    expect(parentOf("D:/ai/src", "D:/ai/src/deep/a.rs")).toBe("D:/ai/src/deep");
    expect(parentOf("D:/ai/src", "D:/ai/src/a.rs")).toBe("D:/ai/src");
    expect(parentOf("D:/ai/src", "D:/ai/src")).toBe("D:/ai/src");
  });
});
