# Tauri Commands & Events

Deliverable 1 of `todos.txt`. Generated from the running code
(`src-tauri/src/commands/*`, `main.rs`) — command names are the snake_case
handlers; the UI invokes them via `ui/src/lib/ipc.ts` (`api.*` wrappers).

## Commands

### Workspace / files
- `pick_workspace_folder`, `agent_set_workspace`, `agent_get_workspace`, `agent_get_workspaces`, `agent_add_workspace`, `agent_remove_workspace`
- `list_directory`, `read_text_file`, `write_text_file`, `path_exists`, `revert_file`, `save_file_as`, `save_file_as_bytes`, `pick_text_file`
- `workspace_create_entry`, `workspace_rename_entry`, `workspace_delete_entry`, `workspace_duplicate_entry`, `workspace_copy_entry`, `workspace_move_entry`, `workspace_reveal_path` *(Explorer right-click actions. Every mutating command resolves absolute-or-relative paths against the active workspace root, rejects `..`/separator escapes and out-of-root targets, and generates collision-free names. Reveal uses `tauri-plugin-opener`.)*
- `git_status`, `git_diff`, `git_history`, `git_commit_diff` *(read-only Source Control / chat Changes card. Porcelain status + numstat stats, unified working-tree or commit diffs, recent commit list. No staging, commit, branch, push or reset is exposed here — git writes remain explicit agent tools.)*
- `start_file_watcher`, `stop_file_watcher`, `file_watcher_active` — watcher re-indexes changed paths into the workspace index (debounced) and emits `workspace://file-changed`
- `index_status`, `index_rebuild`, `index_search`, `index_semantic_search` *(one shared `SearchIndex` feeds lint/search/semantic paths; pluggable `SemanticSearchBackend`, default hybrid embedder with keyword fallback. `semantic_search_codebase` uses the filtered shared index, so there is no second full-tree TF-IDF cache.)*
- `lsp_diagnostics` *(real language-server bridge — rust-analyzer / typescript-language-server / pyright by extension, config via `lspServers`; returns `LspDiagnostics { server, diagnostics }`. Servers are cached per (server, root); `LspManager::shutdown_all` kills them on workspace change and app exit.)*
- `lsp_format` *(`path`, `content` → formatted text via `textDocument/formatting`; same server resolution as diagnostics.)*

### Agent / chat / edit review
- `agent_run_task`, `agent_run_background`, `list_background_tasks`, `abort_background_task`, `background_task_output` *(tails the per-task output ring buffer: streamed assistant tokens + tool/step/done lines, keyed by session; default 200 lines, cap 400; buffer outlives the task so finished tasks stay inspectable)*, `abort_agent_execution`, `pause_agent_execution`, `resume_agent_execution`, `agent_steer` *(Pause parks the active run between prompt chunks/tokens via a per-session `PauseGate`; Resume releases it without losing the KV cache.)*
- `agent_execute_tool`, `agent_batch_execute`, `agent_tool_schemas` *(`tools::dispatch` is the single chokepoint for policy + audit + timeout: every dispatched tool has a 300s wall-clock ceiling; `ask_question`, `send_to_user` and `task` are exempt because they intentionally wait on a human or a child run. `tool_search` discovers MCP tool names/schemas on demand and caches only the discovered entries as native `mcp__server__tool` schemas; catalog changes clear that cache. `check_binary` is a read-only PATH/version probe; `install_package` (auto-detects winget/choco/scoop/apt/dnf/brew, supports `dryRun`) and `run_script` (inline PowerShell/Bash from a scratchpad file) are in `always_ask` and never auto-approved. `update_mcp_server` patches an existing catalog entry, validates it, clears connections and discovered schemas, and `tool_search` rediscovers on demand.)*
- `agent_browser_response` *(resolves a pending `browser_*` tool request after the UI or a connected MCP browser emits `agent://browser-action`; the bridge times out after 30s if nobody answers. `browser_navigate` first performs a bounded HTTP fetch, so readable pages work without a browser pane.)*
- `agent_workflows`, `agent_workflow_save`, `agent_workflow_delete` *(in-app workflow authoring; persisted as `.ai/workflows/<slug>.md`, validated tool allow-list, emits `agent://workflows-changed`. Visual graphs are stored in a `.ai/workflows/<slug>.graph.json` sidecar and compiled into the Markdown directive; the backend rejects malformed graphs (bad version, duplicate/missing nodes, dangling edges, invalid ports, or unconfigured worker/tool/condition/output nodes); deleting a workflow or switching back to Directive mode removes the sidecar.)*
- `agent_workers`, `agent_worker_save`, `agent_worker_delete` *(built-in subagents + `.ai/workers/<slug>.md` specialists; `agent_worker_save` registers the profile globally so `task` can dispatch it immediately, emits `agent://workers-changed`)*
- `agent_respond_hitl`, `agent_respond_permission`, `agent_respond_question`
- `agent_list_pending_edits`, `agent_apply_edits`, `agent_reject_edits`, `agent_resolve_edit_conflict` *(conflict edits: `overwrite=true` force-writes the proposal, checkpointing the disk content it replaced; `false` keeps the disk version and rejects. Only the ids passed in are touched — other conflicts in the group stay actionable.)*
- `agent_apply_edit_hunks`, `agent_reject_edit_hunks` *(per-hunk review: unified diffs are split into content-hashed `EditHunk` rows with stable IDs. Decide one hunk without touching its siblings; rejected IDs are persisted in the config-dir denylist so they stay rejected after restart. Each decision emits `agent://edit-hunk-decided`. The file/group APIs above remain as wrappers.)*
- `agent_checkpoint_list`, `agent_checkpoint_restore` *(turn-scoped rewind UI — P5.1: the finished-turn **Rewind** action opens a menu to restore **code + conversation**, **conversation only**, or **code only**. `lib/rewind.ts` picks, per file edited at/after the turn's timestamp, the earliest pre-apply snapshot so one restore per path rolls the file back cleanly; conversation restore reuses `truncateMessages`, code restore calls `agent_checkpoint_restore`. Shell-command changes are not covered.)*, `agent_git_checkpoint_cmd`, `agent_git_checkpoints_cmd`, `agent_git_revert_cmd`
- `agent_run_verify` *(post-apply verify pass: reads `.ai/verify.json` `{ command, cwd?, timeoutSecs? }` or a per-language default (`cargo check` / `npx tsc --noEmit` / `python -m py_compile`), runs it in the workspace, merges LSP diagnostics for the touched files, truncates output to 4000 chars. Returns `VerifyRun { ok, command, exitCode?, report }` and emits `agent://verify-result`. The orchestrator runs the same harness after applying edits, with a 2-pass self-heal cap.)*
- `session_append`, `session_load`, `session_tail`, `session_fork`, `session_delete_chat`, `session_projects`, `console_history`
- `context_status`, `context_set_system_prompt`, `context_set_file_buffer`, `context_set_selection`, `context_push_turn` *(Phase 2)*
- `agent_attach_file`, `agent_detach_file`, `agent_list_attachments` *(session RAG index: `AttachmentsPanel` in the composer lists path/size/chunk count, attaches via `pick_text_file`, detach clears the backend entry)*

### Automations / scheduler
- `automation_list`, `automation_save`, `automation_delete`, `automation_set_enabled` *(persisted to `automations.json` in the app config dir; `save` validates name, future `at`, `every >= 10s`, 5-field cron, and non-empty event name)*
- `automation_run_now`, `automation_mark_read`, `automation_mark_all_read`, `automation_preview_next_run` *(manual trigger, unread bookkeeping, and local-time preview of the next fire time)*
- `automation_fire_event`, `automation_status` *(fire all enabled `event` automations by name; status returns `{ total, enabled, unread, needsAttention, nextRunAt }`)*
- Triggers: `{ kind: "at", at }`, `{ kind: "every", seconds }`, `{ kind: "cron", expr }`, `{ kind: "event", name }`. Actions: `{ kind: "prompt", prompt, workspace? }` (runs an 8-step agent task) or `{ kind: "shell", command, cwd?, approved }` (approval required; 120s timeout). A missing workspace pauses the automation; a failed run is recorded and later runs still fire.
- Built-in `event` producers (opt-in: only enabled automations with an exact name match launch): `agent.done`, `agent.error`, `agent.step`, `agent.subtask`, `agent.tool.<status>`, `agent.tool.<tool>.<status>`, `mcp.tool.<status>`, `mcp.<tool>.<status>`, `workspace.changed`. `agent://tool-event` maps `call_mcp_tool` to the `mcp.*` names and parses the MCP tool from the event summary. `automation://event` is deliberately not a producer, so automation results cannot recursively trigger other automations. Other/plugin events can still be fired through `automation_fire_event`.

### Policy / security / skills *(Phase 3: `agent_policy_save`)*
- `agent_policy_snapshot`, `agent_policy_save`, `agent_set_yolo`, `agent_grant_path`, `agent_revoke_path`, `agent_audit_log` *(P5.3: `agent_policy_save` also accepts `autoApprove` — a per-category map (`read`/`edit`/`shell`/`gitWrite`/`mcp`/`browser`/`other`) that auto-allows matching tools in `policy::check`. Tools in `always_ask` (e.g. `download_file`) and any red-zone (`__red_zone__` synthetic deny rule) bypass the matrix.)*
- `security_status`, `api_auth_token_set`, `privacy_mode_set` *(C2: `security_status` reports the encrypted-secret backend, stored secret count, loopback auth/privacy state without exposing token values; `api_auth_token_set` stores/clears the bearer token through the encrypted secret store; `privacy_mode_set` persists the Privacy Mode gate that blocks hub/media/web/update extras.)*
- `agent_modes`, `workflow_enforce_tools` *(explicit allow-list activation; the run path now re-reads the selected workflow so API callers cannot bypass `allowedTools`)*, `agent_reset_mcp`, `mcp_catalog_load`, `mcp_catalog_save`, `mcp_server_probe`, `mcp_status` *(spawn/reuse, `tools/list`, cached; ui wrapper: `mcpServerProbe` → `McpProbeResult`. Settings exposes a per-server **Test** button + per-tool enable checkboxes backed by `McpServerConfig.allowedTools`. At call time `call_mcp_tool` refuses disabled servers and tools outside the allow-list (blank = allow all; trailing `*` = prefix match). `mcp_status` reads persisted health from `mcp-status.json` — `{ ok, toolCount, error, checkedAt }` per server — and the composer shows the enabled tool count. Catalog changes clear the discovered-schema cache; launches no longer pin every MCP schema into the prompt. stdio framing caps headers at 16 KiB and payloads at 4 MiB; HTTP calls and EOF waits are bounded.)*
- `skill_install`, `skill_uninstall`, `skill_install_sample`, `skill_import_dialog`, `skill_set_active`
- `knowledge_scan`, `knowledge_report_cmd`

### Models / inference
- `model_status`, `loaded_model_path`, `load_model_from_path`, `auto_load_model`, `unload_model`, `pick_and_load_model`
- `embedding_model_status`, `embedding_model_load`, `embedding_model_unload`, `embed_texts` *(dedicated local GGUF embedder, separate from the generation pool; powers codebase semantic search + attached-file RAG, with keyword/hashed-n-gram fallback when unloaded)*
- `stream_inference`, `cancel_inference`, `autocomplete_generate`, `voice_transcribe_data` *(`stream_inference` is also the Ask-mode chat-complete path: single turn, zero tool loop, `active_pool` fallback to a routed remote Editor provider; the composer's Settings → Agent "Ask uses chat completion" toggle routes Ask through it instead of `agent_run_task`)*
- `list_remote_models`, `configure_remote_model`, `list_downloaded_models`, `hf_search`, `hf_download_model`, `hf_list_active`, `hf_cancel_download`, `hf_pause_download`, `hf_resume_download`, `delete_downloaded_model`, `models_dir_info`, `open_models_dir`, `local_model_config_save`, `local_model_configs_load`
- `providers_list`, `providers_upsert`, `providers_remove`, `providers_set_role`, `providers_clear_role`, `providers_route`
- `llama_server_latest_release`, `llama_server_status`, `llama_server_download`, `llama_server_cancel_download`, `llama_server_start`, `llama_server_stop`, `llama_server_open_dir` *(standalone llama.cpp server: discovers prebuilt release assets for the current platform, streams the archive into `<app-data>/llama-server/`, extracts it, persists the binary path in `install.json`, and manages the child process.)*

### Misc / plumbing
- `settings_load`, `settings_save`, `system_info`, `update_check`, `updater_configured`
  - `settings.json` also persists `roleThinking` (`planner` / `editor` / `autocomplete` = `true` / `false`; an omitted key means model default; all roles default to unset). These opt-in modes stamp `enableThinking` onto `InferenceRequest`: local GGUFs replay the reasoning-branch text parsed from their own chat template at load time (no hardcoded markers), and remote providers receive `chat_template_kwargs` only when the provider declares `supportsThinking` (with a configurable `thinkingFlag`). Agents/tools that do not expose such a switch ignore the setting.
- `api_server_start`, `api_server_status`, `api_server_stop` *(loopback OpenAI shim + `POST /v1/agent/tasks`, `GET /v1/agent/sessions/{id}/trace`, `GET /v1/agent/sessions/{id}/stream` SSE, `POST /v1/agent/tasks/{id}/cancel`, `GET /v1/agent/jobs` (alias `/v1/jobs`), `POST /v1/agent/jobs/{jobId}/cancel`, `POST /v1/agent/sessions/{id}/interrupt`, `/pause`, `/resume`, agent-card aliases (`/v1/agent/card.json`, `/v1/agent/card`, `/.well-known/agent-card.json`). Routes accept an optional loopback bearer token (card routes stay public for discovery); a terminal session/job event closes the SSE stream. The SSE feed mirrors token, prompt-eval, step, subtask, tool, permission, plan, subagent, background, trace, `done`/`error`, session and job events, plus `step_started` / `step_completed` / `tool_delta`.)*
- `terminal_spawn`, `terminal_write`, `terminal_kill`, `terminal_list` *(interactive shell — backend complete; drawer in Phase 3)*
- Smoke: `smoke_active`, `smoke_boot_ok`, `smoke_fail`

## Events

### Engine status (main.rs emitter)
- `inference-token`, `inference-done`, `inference-error`, `inference-prompt-eval`, `execution-aborted`, `console-log` *(token/step/subtask/prompt-eval/done/error are also mirrored into the bounded per-session SSE feed consumed by `/v1/agent/sessions/{id}/stream`.)*

### Model
- `model-loaded`, `model-load-progress`, `model-path`
- `llama-server-download-progress` — payload `{ phase, asset, receivedBytes, totalBytes, percent, message, done, cancelled, error }`; `phase` is `downloading` / `extracting` / `done` / `error` / `cancelled`.
- `llama-server-log` — payload `{ stream: "stdout" | "stderr" | "status", line }` from the managed standalone server process.

### Agent channel (`agent://` prefix)
- `agent-step`, `agent-subtask`, `agent-knowledge` *(both `agent-step`/`agent-subtask` and the legacy `agent://step`/`agent://subtask` aliases are subscribed by `subscribeEngineEvents`; the same payloads are mirrored to loopback SSE. The UI shows both under `onStep` / `onSubtask`.)*
- `agent://tool-event`, `agent://tool-output`, `agent://plan-step`, `agent://todo-update` *(`agent://tool-event` carries an optional `exit_code` (from `ToolResult.stats.exit_code`) surfaced as a live badge in the transcript.)*
- `agent://tool-parse-error` *(A7: unrepairable native/text tool calls surface a structured `ToolParseIssue` — tool name, offending parameter, reason — in the timeline and SSE feed instead of silent failure; common JSON near-misses are repaired before parsing. Legacy `call:` / `<|tool_call>` calls are recovered as `repaired` issues and the raw markup is hidden in the UI.)*
- `agent://browser-action` *(pending `browser_*` tool request `{ id, action, params, timeoutSecs }`; answer with `agent_browser_response`.)*
- `agent://hitl-gate`, `agent://permission-request`, `agent://question-request` *(rendered as inline cards in the chat message-list footer, not modal overlays; decisions still go through `agent_respond_hitl` / `agent_respond_permission` / `agent_respond_question`. Permission requests are also mirrored into the SSE feed so headless clients can answer them.)*
- `agent://aborted`, `agent://paused`, `agent://resumed` *(pause/resume payload `{ sessionId, paused: boolean }`; `useAgentStream` swaps the stage to **Paused / frozen** and restores the pre-pause stage on resume.)*
- `agent://steer-applied`, `agent://terminal-output`
- `agent://bg-task-event`, `agent://context-trimmed`
- `agent://job-updated`, `agent://job-cancel` *(F1: payload is a `JobInfo` snapshot plus `type: "job.updated" | "job.cancel"`; also mirrored into the per-session loopback SSE feed. See `docs/LLM_INTEGRATION.md` for the HTTP job API.)*
- `agent://run-trace` *(Phase 1 — per-generation-step `RunTraceEvent`: sessionId, stepIndex, group, tools, durationMs, tokensIn/Out, outcome, timestampMs)*
- `agent://file-changed`, `agent://edit-proposed`, `agent://edit-applied`, `agent://edit-failed`, `agent://edit-hunk-decided` *(payload `{ sessionId, hunkId, decision: "applied" | "rejected", path? }`; emitted by the per-hunk review commands.)*
- `agent://verify-result` *(post-apply verify outcome: `{ sessionId, ok, command, exitCode?, output, timestampMs }`)*
- `agent://subagent-run` *(first-class `task` subagent lifecycle: `{ parentSessionId, childSessionId?, profile, status: "started" | "completed" | "error", summary?, startedAt, durationMs?, leasedWorkers? }`, emitted at child start and end. Nesting capped by `MAX_SUBAGENT_DEPTH` (2); a busy engine pool returns a structured "pool busy" tool error.)*
- `agent://hook` *(P3.1 workspace hooks: `{ event: "pre_tool_use" | "post_tool_use" | "session_start", tool?, status, detail?, sessionId }`. Emitted on a `pre_tool_use` deny and when `session_start` captures stdout. Configured in `.ai/hooks.json` — see `manual-test-script.md` step 24 for the schema and a working example.)*
- `agent://skills-changed` *(P3.4: empty payload; emitted by `skill_set_active`, `skill_install`, `skill_import_dialog`, `skill_install_sample`, `skill_uninstall`. `useAgentStream` re-dispatches a `vencoder-skills-changed` DOM event that refreshes the Settings → Skills list.)*
- `agent://workflows-changed`, `agent://workers-changed` *(payload `{ name, action: "saved" | "deleted" }`; emitted by the workflow/worker CRUD commands. The composer and Agents page refresh their pickers on these events.)*

### Automations
- `automation://event` — payload `{ id, name, status, detail, exitCode?, output, at }`; `status` is `started` / `completed` / `failed` / `paused` / `event` (the last is emitted by `automation_fire_event`). The Settings → Automations panel keeps the latest 20 events, refreshes the list/status on every event, and marks results unread. `automation_fire_event` is also the manual way to exercise any `event` trigger; built-in lifecycle/tool producers fire enabled automations directly and `automation://event` itself is excluded to prevent recursion.

### Workspace
- `workspace://file-changed`
- `index://progress` — payload `{ phase: "start" | "done", status?: IndexStatus }`; emitted by `index_rebuild`, consumed by `subscribeEngineEvents` (`onIndexProgress`) to drive the header `IndexStatusChip`.
- `index://stale` — payload `{ paths: number }`; emitted by the watcher after a batch of at least 5 changed paths. `useAgentStream` exposes `indexStale` and the composer offers **Rebuild** / dismiss.

### Frontend DOM events (renderer-internal, not Tauri)
- `vencoder-open-editor` (detail: absolute path string) — opens `/editor?path=…`
- `vencoder-prefill-composer` (detail: prompt string) — pre-fills the chat composer
- `vencoder-insert-composer` (detail: text string) — appends to the chat composer draft (used by the Terminal drawer's **Mention** action)
- `vencoder-send-prompt` (detail: text string) — submits a prompt (used by Retry/Regenerate on a turn)
- `vencoder-edit-request` (detail: `{ index, text }`) — loads a prior user message back into the composer for editing
- `vencoder-focus-composer` — focuses the composer input
- `vencoder-undo-turn` — P5.1: reverts the last exchange (restores code + truncates the conversation). Dispatched by the `/undo` and `/rewind` slash commands and by double-`Esc` in the transcript.
- `vencoder-skills-changed` — dispatched by `useAgentStream` on `agent://skills-changed`; refreshes the Settings → Skills list
- `vencoder-recipes-refresh` — dispatched by `AgentRecipesManager` after workflow/worker save or delete; refreshes the composer pickers

## Subscribe in the UI
- Engine events: `subscribeEngineEvents` (`ui/src/lib/ipc.ts`) — returns an unsubscribe fn. It registers both step/subtask spellings plus `index://stale`.
- Terminal output: `subscribeTerminalOutput` → `agent://terminal-output` payload `{ id, data, stream: "stdout" | "stderr" | "exit", exitCode }`.
- Automations: `api.automationList/Save/Delete/SetEnabled/RunNow/MarkRead/MarkAllRead/FireEvent/Status/PreviewNextRun`; listen with `automation://event`. The panel is reachable from Settings → Automations and `/automation`.
- Agent stream context: `useAgentStreamContext()` exposes `indexStale` / `dismissIndexStale`; `ChatComposer` also polls `contextStatus()` and `mcpStatus()` to render the context meter and MCP tool-count chip.