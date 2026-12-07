import type { ChatSegment } from "./chatParse";

export type ActivityCategory = "commands" | "edits" | "thoughts" | "reads" | "tools";

export interface ActivityItem {
  category: ActivityCategory;
  kind: "tool" | "thought" | "diff";
  name: string;
  detail?: string;
  status?: string;
  durationMs?: number;
}

export interface ActivitySummary {
  counts: Record<ActivityCategory, number>;
  items: ActivityItem[];
  total: number;
}

const COMMAND_TOOLS = new Set([
  "execute_terminal_command",
  "run_tests",
  "run_python",
  "run_javascript",
  "start_shell",
  "write_shell",
  "stop_shell",
  "install_package",
  "run_script",
]);

const EDIT_TOOLS = new Set([
  "apply_file_diff",
  "write_file",
  "create_folder",
  "copy_file_or_folder",
  "move_file_or_folder",
  "delete_file_or_folder",
  "apply_patch",
  "notebook_edit",
]);

const READ_TOOLS = new Set([
  "glob_search_codebase",
  "search_file_contents",
  "semantic_search_codebase",
  "view_file_structure",
  "read_file_range",
  "read_file_chars",
  "list_dir",
  "list_files",
  "read_skill",
  "read_plan",
  "get_scratchpad_folder",
  "git_status",
  "git_diff",
  "git_blame",
  "git_pr_status",
  "git_ci_status",
  "summarize_changes",
  "read_lints",
  "recall_memory",
  "view_repo_map",
  "suggest_skills",
  "attach_file",
  "search_attached_files",
  "tree_sitter_query",
  "detach_file",
  "analyze_bug",
  "review_code",
  "browse_web",
  "web_search",
  "web_extract",
  "lsp_definition",
  "lsp_references",
  "lsp_hover",
  "lsp_document_symbols",
  "lsp_workspace_symbols",
  "lsp_implementation",
  "lsp_call_hierarchy",
  "list_mcp_resources",
  "read_mcp_resource",
  "list_shells",
  "read_shell",
  "read_many_files",
  "read_image",
  "worktree_list",
  "fetch_rules",
  "get_internal_docs",
  "list_agents",
  "read_agent",
  "task_list",
  "task_get",
  "check_binary",
]);

function categoryForTool(name: string): ActivityCategory {
  if (COMMAND_TOOLS.has(name)) return "commands";
  if (EDIT_TOOLS.has(name)) return "edits";
  if (READ_TOOLS.has(name)) return "reads";
  return "tools";
}

function firstLine(text: string | undefined): string | undefined {
  const line = (text ?? "").split("\n", 1)[0]?.trim() ?? "";
  return line.length > 0 ? line.slice(0, 180) : undefined;
}

/** Collapse one assistant turn into OpenCode-style activity counts and the
 *  detail rows needed when the summary is expanded. Counts come only from
 *  persisted/rendered segments so they stay stable after a reload. */
export function buildActivitySummary(segments: readonly ChatSegment[]): ActivitySummary {
  const items: ActivityItem[] = [];
  for (const seg of segments) {
    if (seg.kind === "reasoning") {
      items.push({
        category: "thoughts",
        kind: "thought",
        name: "thought",
        detail: firstLine(seg.text),
      });
    } else if (seg.kind === "tool") {
      items.push({
        category: categoryForTool(seg.name),
        kind: "tool",
        name: seg.name.replaceAll("_", " "),
        detail: firstLine(seg.text || seg.args),
        status: seg.status,
        durationMs: seg.durationMs,
      });
    } else if (seg.kind === "diff") {
      items.push({
        category: "edits",
        kind: "diff",
        name: seg.path || "file diff",
        detail: firstLine(seg.text),
      });
    }
  }
  const counts: Record<ActivityCategory, number> = {
    commands: 0,
    edits: 0,
    thoughts: 0,
    reads: 0,
    tools: 0,
  };
  for (const item of items) counts[item.category] += 1;
  return { counts, items, total: items.length };
}
