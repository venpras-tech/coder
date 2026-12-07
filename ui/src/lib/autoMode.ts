/**
 * Auto mode does not classify prompts with a greeting/keyword list. The model
 * decides from the request and the live tool descriptions whether to answer
 * directly or call a tool, matching Cursor / Claude Code / opencode. Every
 * turn therefore runs the agent loop; a plain answer is a valid final result.
 */
export function classifyAutoMode(_prompt: string): "ask" | "agent" {
  return "agent";
}
