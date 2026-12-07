# Agent tool parity survey (2026-11-30)

Scope: built-in tools advertised by Claude Code, OpenCode, Cursor Agent, Cline, Gemini CLI,
GitHub Copilot CLI, Windsurf/Devin, and Aider, mapped against the 115 tools registered in
`src-tauri/src/agent/mod.rs` (`ToolCall::all_tool_names()`) and `src-tauri/src/agent/registry.rs`.

## Already covered

| Capability | External names | This app |
|---|---|---|
| File read | Read / read / read_file | `read_file_range`, `read_file_chars`, `list_dir`, `list_files`, `view_file_structure`, `read_many_files` |
| File write/edit | Write, Edit / write, edit | `write_file`, `apply_file_diff`, `create_folder`, `copy_file_or_folder`, `move_file_or_folder`, `delete_file_or_folder` |
| Multi-file patch | apply_patch / patch | `apply_patch` (multi-file `*** Begin Patch`) and `apply_file_diff` (single file) |
| Notebook cells | notebook_edit | `notebook_edit` |
| Glob / grep | Glob, Grep / glob, grep | `glob_search_codebase`, `search_file_contents`, `tree_sitter_query` |
| Semantic search | codesearch / semantic | `semantic_search_codebase`, `view_repo_map` |
| LSP navigation | LSP / lsp | `lsp_definition`, `lsp_references`, `lsp_hover`, `lsp_document_symbols`, `lsp_workspace_symbols`, `lsp_implementation`, `lsp_call_hierarchy` |
| Shell | Bash, PowerShell / bash / shell | `execute_terminal_command`, `run_python`, `run_javascript`, `calculate`, plus persistent `start_shell`, `read_shell`, `write_shell`, `list_shells`, `stop_shell` |
| Tests / lint | — / — | `run_tests`, `read_lints` |
| Web | WebSearch, WebFetch / websearch, webfetch | `web_search`, `web_extract`, `browse_web`, `download_file` |
| Browser automation | Cursor / Cline / Copilot browser tools | `browser_navigate`, `browser_click`, `browser_type`, `browser_scroll`, `browser_screenshot`, `browser_console` (event bridge for a connected browser pane/MCP browser) |
| Skills | Skill / skill / use_skill | `create_skill`, `read_skill`, `suggest_skills` |
| Todos / plans / tasks | TodoWrite, EnterPlanMode / todowrite | `set_todo_list`, `get_todo_list`, `mark_todo_item_done`, `create_plan`, `read_plan`, `update_plan`, `execute_plan`, `task_list`, `task_get`, `task_update`, `task_add_dependency`, `update_topic` |
| Subagents / teams | Agent, Task / task | `task` (+ profiles), `summarize_changes`, `list_agents`, `read_agent`, `write_agent`, `team_create`, `team_delete` |
| Ask / notify | AskUserQuestion / question | `ask_question`, `send_to_user`, `attempt_completion` |
| MCP tools + resources | MCP / MCP | `call_mcp_tool`, `list_mcp_servers`, `add_mcp_server`, `update_mcp_server`, `remove_mcp_server`, `tool_search`, `list_mcp_resources`, `read_mcp_resource` |
| Self-bootstrap (binaries, packages, scripts) | Claude Code permissions / Cursor Auto-review / OpenCode shell | `check_binary`, `install_package`, `run_script` |
| Git / worktrees | via shell / worktree tools | `git_status`, `git_diff`, `git_commit`, `git_blame`, `git_checkpoint`, `git_revert`, `git_push`, `git_pull`, `git_create_branch`, `git_pr_status`, `git_ci_status`, `create_pr`, `worktree_list`, `worktree_create`, `worktree_remove` |
| Attachments / voice / vision | /paste, /voice, image read | `attach_file`, `search_attached_files`, `detach_file`, `transcribe_audio`, `read_image` |
| Image generation | Cursor image generation | `generate_image` (existing media generation core) |
| Memory / rules / docs | Copilot memory, Cursor rules | `remember_memory`, `recall_memory`, `fetch_rules`, `get_internal_docs` |
| Scheduling | Claude Code cron | `cron_create`, `cron_list`, `cron_delete` |
| Context lifecycle | Cline / Gemini CLI | `condense`, `attempt_completion` |

## Closed gaps

All planned tools from the original survey are now registered, dispatched, policy-classified,
and advertised in the live tool catalog:

- LSP navigation: definition, references, hover, document/workspace symbols, implementation,
  call hierarchy.
- MCP resources: `resources/list` / `resources/read` through all configured servers.
- Persistent shells, multi-file patches, notebook edits, batch reads, image read/generation.
- Git worktrees, browser action bridge, cron scheduling, cross-agent messaging and teams.
- Rules/internal docs search, task dependencies/topics, condense and attempt completion.
- Environment self-bootstrap: PATH/version probes (`check_binary`), OS package manager installs with
  dry-run previews (`install_package`), and inline PowerShell/Bash scripts (`run_script`).
  MCP servers can be added, patched (`update_mcp_server`) or removed; cached connections and
  discovered tool schemas are invalidated immediately and rebuilt by `tool_search`.

## Notes

- Slash commands (Aider `/add`, `/diff`, `/model`, etc.) are UI affordances, not agent tools;
  equivalent capabilities are covered above.
- Windsurf/Devin adds linter integration, package detection and a 20-call cap; linter coverage is
  `read_lints` + `run_tests` here, and step budgets are already enforced by the orchestrator.
- Browser tools emit `agent://browser-action` and await `agent_browser_response`; `navigate` also
  performs a bounded HTTP fetch so a browser pane is not required for readable web pages.
- `list_files` is workspace-recursive by default (2000-file cap, `.gitignore` respected, `.git`
  skipped); pass `recursive:false` for immediate children only. `glob_search_codebase` accepts
  multiple glob patterns separated by spaces or commas; `search_file_contents` takes a regex, so
  `ListFiles|ListDir|SearchFileContents` matches any of those terms. Several independent tool
  calls can be emitted in one turn and are executed in parallel batches.
- LSP operations require a configured language server. Unsupported operations return a visible
  "No LSP response" tool result rather than a silent failure. Tool schemas use 1-based editor
  line/column values; the tools layer converts them to/from the LSP protocol's 0-based positions.
