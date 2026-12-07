import { describe, expect, it } from "vitest";
import { closeTabPaths, withDirtyPath } from "./workspaceTabs";

const tabs = ["a.ts", "b.ts", "c.ts", "d.ts"];

describe("withDirtyPath", () => {
  it("returns the identical Set when the flag is unchanged", () => {
    const paths = new Set(["a.ts"]);
    expect(withDirtyPath(paths, "a.ts", true)).toBe(paths);
    expect(withDirtyPath(paths, null, false)).toBe(paths);
  });

  it("adds and removes dirty markers", () => {
    const empty = new Set<string>();
    expect([...withDirtyPath(empty, "b.ts", true)]).toEqual(["b.ts"]);
    expect([...withDirtyPath(new Set(["b.ts"]), "b.ts", false)]).toEqual([]);
  });
});

describe("closeTabPaths", () => {
  it("keeps the active tab when it is not being closed", () => {
    expect(closeTabPaths(tabs, "c.ts", ["a.ts"])).toEqual({
      tabs: ["b.ts", "c.ts", "d.ts"],
      activePath: "c.ts",
    });
  });

  it("falls back to the nearest remaining tab when the active tab closes", () => {
    expect(closeTabPaths(tabs, "c.ts", ["c.ts"])).toEqual({
      tabs: ["a.ts", "b.ts", "d.ts"],
      activePath: "d.ts",
    });
  });

  it("clears the active tab when all tabs close", () => {
    expect(closeTabPaths(tabs, "b.ts", tabs)).toEqual({ tabs: [], activePath: null });
  });

  it("keeps the clicked tab active when all other tabs close", () => {
    expect(closeTabPaths(tabs, "a.ts", ["a.ts", "b.ts", "d.ts"])).toEqual({
      tabs: ["c.ts"],
      activePath: "c.ts",
    });
  });
});
