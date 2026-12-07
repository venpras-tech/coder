import { describe, expect, it } from "vitest";
import { parseWorkflowInvocation, workflowDirective, workflowPrompt } from "./workflowPrompt";

const workflow = {
  name: "release-prep",
  description: "Bump, test, tag",
  allowedTools: ["read_file_chars"],
  systemPrompt: "Follow the release checklist.",
  worker: "review",
};

describe("workflowPrompt", () => {
  it("mirrors the backend directive including the recommended worker", () => {
    const directive = workflowDirective(workflow);
    expect(directive).toContain("Follow the release checklist.");
    expect(directive).toContain("`review` worker");
    expect(workflowPrompt(workflow, "ship v2")).toBe(`${directive}\n\nGoal: ship v2`);
  });

  it("supplies a sensible default directive for empty workflow bodies", () => {
    expect(workflowDirective({ ...workflow, systemPrompt: "", worker: null })).toContain(
      "You are executing the `release-prep` workflow",
    );
  });

  it("parses only registered /name invocations", () => {
    expect(parseWorkflowInvocation("/release-prep ship v2", ["release-prep"])).toEqual({
      name: "release-prep",
      goal: "ship v2",
    });
    expect(parseWorkflowInvocation("/unknown goal", ["release-prep"])).toBeNull();
    expect(parseWorkflowInvocation("plain text", ["release-prep"])).toBeNull();
  });
});
