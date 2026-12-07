import { describe, expect, it } from "vitest";
import { buildActivitySummary } from "./activitySummary";
import type { ChatSegment } from "./chatParse";

const segments: ChatSegment[] = [
  { kind: "reasoning", text: "First I should inspect the repo." },
  { kind: "tool", name: "list_dir", status: "success", text: "src", durationMs: 12 },
  { kind: "tool", name: "execute_terminal_command", status: "success", text: "npm test", durationMs: 3400 },
  { kind: "tool", name: "write_file", status: "success", text: "wrote src/a.ts" },
  { kind: "tool", name: "call_mcp_tool", status: "error", text: "server failed" },
  { kind: "diff", path: "src/a.ts", text: "+1 line" },
];

describe("buildActivitySummary", () => {
  it("buckets segments into activity counts", () => {
    const summary = buildActivitySummary(segments);
    expect(summary.counts).toEqual({
      commands: 1,
      edits: 2,
      thoughts: 1,
      reads: 1,
      tools: 1,
    });
    expect(summary.total).toBe(6);
  });

  it("returns zero counts for a plain answer", () => {
    expect(buildActivitySummary([{ kind: "text", text: "hello" }]).total).toBe(0);
  });
});
