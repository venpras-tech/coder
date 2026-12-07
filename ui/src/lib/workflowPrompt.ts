import type { WorkflowInfo } from "./ipc";

/** Frontend mirror of the backend workflow directive. Kept in one place so
 * composer hints and the agent run describe a workflow the same way. */
export function workflowDirective(workflow: Pick<WorkflowInfo, "name" | "systemPrompt" | "worker">): string {
  let directive = workflow.systemPrompt.trim()
    ? workflow.systemPrompt.trim()
    : `You are executing the \`${workflow.name}\` workflow. Follow the workflow's steps carefully, verify after each change, and report what you did.`;
  if (workflow.worker) {
    directive += `\n\nUse the \`${workflow.worker}\` worker for focused delegated steps where it helps.`;
  }
  return directive;
}

/** Full prompt shown to callers that need a single string (authoring/tests). */
export function workflowPrompt(
  workflow: Pick<WorkflowInfo, "name" | "systemPrompt" | "worker">,
  goal: string,
): string {
  return `${workflowDirective(workflow)}\n\nGoal: ${goal}`;
}

/** Parse `/name <goal>`; returns null when the text is not a workflow call. */
export function parseWorkflowInvocation(
  text: string,
  names: readonly string[],
): { name: string; goal: string } | null {
  const match = text.trim().match(/^\/([^\s]+)(?:\s+([\s\S]*))?$/);
  if (!match) return null;
  const name = match[1].toLowerCase();
  if (!names.some((candidate) => candidate.toLowerCase() === name)) return null;
  return { name, goal: (match[2] ?? "").trim() };
}
