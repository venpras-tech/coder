# Manual Test Script

Deliverable 2 of `todos.txt`. Run through in order. Prereqs: a local model
loaded (or a remote editor provider routed), a workspace folder opened, and the
app running with `npm run tauri dev` (or the packaged build).

## 0. Startup
- [ ] App boots; the loaded model is shown in the composer; no banner errors.
- [ ] The selected model is shown only in the composer. Clicking it opens `/models`.
      There is no model name in the title bar or side menu, and no **Unload** button.
- [ ] Open a workspace (pick a small repo, e.g. this one). File tree populates;
      `.git`, `node_modules`, `target`, `dist` are absent.

## 0b. Workspace-only editor + file/source-control actions
- [ ] The side menu has **no Editor** entry; opening an old `/editor?path=…` link
      lands on `/workspace` with that file open in a tab.
- [ ] Right-click a file or folder in Explorer: **New File**, **New Folder**,
      **Rename**, **Duplicate**, **Copy**, **Cut**, **Paste**, **Copy Path**,
      **Reveal in File Explorer**, **Add to chat context**, **Delete**.
      Right-click empty Explorer space creates at the workspace root.
- [ ] Created/renamed/duplicated/moved/deleted entries appear in the tree without
      a restart, and paths outside the workspace root are rejected by the backend.
- [ ] In the activity rail click **Source Control**: the **Changes** tab lists
      working-tree files with status and `+/−` counts; **History** lists commits.
      Clicking a file or commit opens a read-only unified diff.
- [ ] Chat shows a compact **Changes** card (file count, `+/−`, branch) above the
      transcript; expanding it lists modified files and opens the same diff.

## 1. Propose → accept (edit review loop)
1. On `/chat` (or `/workspace`), ask: *"Add a doc comment to the top of <file> and change the function name `oldName` to `newName`."*
2. Wait for an edit proposal → the review panel appears with a diff for the file
   (`agent://edit-proposed`).
   - [ ] Diff highlights `+`/`−` lines; buttons **Apply**, **Reject** visible per edit.
3. Click **Apply**.
   - [ ] `agent://edit-applied` fires; the editor pane (Workspace route) reloads the
         file and shows a green "File updated by the agent — reloaded from disk" toast.
   - [ ] The proposed chat segment flips to **applied** in the transcript.

## 2. Undo last agent changes (checkpoints)
4. In the editor pane header click **History**.
   - [ ] The panel lists the snapshot the agent took before applying (time + edit id).
5. Click **Restore** on that snapshot.
   - [ ] The file reverts to the pre-edit content; toast "Restored snapshot from …".
   - [ ] `original`/Context state resyncs (Ctrl+S shows "Saved", not "Save (Ctrl+S)").

### 2b. Rewind a turn (P5.1)
6. After a turn that edited a file, hover that assistant turn and click **Rewind**.
   - [ ] The dialog shows how many files the turn changed (e.g. "1 file").
7. Pick **Restore code and conversation** → **Rewind**.
   - [ ] The edited file reverts to its pre-turn content; messages after the anchor
         are dropped; activity log shows "Rewound conversation and 1 file …".
   - [ ] **Rewind** again on an earlier turn offers **Restore conversation only** and
         **Restore code only**; code modes are disabled when the turn changed nothing.

## 3. Mid-run route switch
6. Start a long agent task (e.g. *"explore the codebase and summarize all match
   handlers"*), and while it is running switch `/workspace` ↔ `/chat` and back.
   - [ ] Stream keeps rendering on the chat page; status banner stays "Running".
   - [ ] No duplicate activities / no gate re-open modal (the HITL text-parser is
         gone; gating is event-only).

## 4. Permission gate (non-YOLO ask)
7. Ensure YOLO is **off** on the Security page. Ask the agent to run a command not
   covered by any policy rule (e.g. `whoami` or a bare `curl`).
   - [ ] A permission request appears inline at the bottom of the chat transcript
         (no modal/overlay; the composer stays visible). Choose **Allow once** and
         confirm the run; deny another and confirm the tool is skipped.

## 5. Search index (Phase 3)
8. Go to `/project`. In the search strip type a symbol name (e.g. `index_search`),
   press **Search** (text mode).
   - [ ] Status line shows indexed file/chars after the lazy build; results list
         `path:line` + preview.
9. Click a result.
   - [ ] Opens the file in the editor at that file (via `vencoder-open-editor`).
10. Toggle **Semantic** and search a phrase (e.g. "workspace text index").
    - [ ] Keyword-fallback stub returns the top files (best-effort; may mismatch).
11. Add an ignore line to `.gitignore` (e.g. `*.txt`), press **Rebuild index**.
    - [ ] `.gitignore`-matching files disappear from results.
12. Look at the app header chip (left of the top status): it shows file/char count
    and last-built time; clicking it re-indexes.
    - [ ] While rebuilding the chip shows a busy dot; opening a folder or editing a
          watched file auto-refreshes counts via `index://progress` /
          `workspace://file-changed`.
13. In the chat composer's `@` menu pick **Codebase** → a search box appears; type a
    symbol, click a hit.
    - [ ] The file path is added as a context chip.

## 5b. MCP servers (Settings → MCP)
14. In **Settings → MCP**, add a stdio server (e.g. `npx @modelcontextprotocol/server-filesystem <workspace>`).
15. Press **Test** on the server row.
    - [ ] Row shows `✓ N tools` (or a red error); tools are listed as checkboxes.
16. Uncheck one tool, press **Apply**.
    - [ ] With the server disabled **Test** is disabled; a disabled server (or an
          unchecked tool) makes `call_mcp_tool` return a "not enabled" error instead
          of running.
17. Use the sidebar **workspace switcher** (footer) to pick a previously opened
    folder; **Open folder…** browses for a new one.
    - [ ] Selecting a root navigates to `/project` and reindexes it; recent roots
          persist across restarts.
18. Apply an edit that breaks the build (or press **Re-run verify** in the
    edit-review panel).
    - [ ] A verify toast shows pass/fail with the command; the activity log records
          `agent://verify-result`. A failing verify nudges the agent to self-heal
          (up to 2 passes) and merges LSP diagnostics for the touched files.
19. Ask the agent: *"Use the explore subagent to find where session keys are
    built."*
    - [ ] The timeline gains a **Subagents** section showing the profile badge,
          a one-line summary and the duration once it finishes.
    - [ ] Clicking **View log** expands Backend activity filtered to that
          profile; the clear chip removes the filter.
    - [ ] Ask for several `task` calls in one reply when all workers are busy:
          a structured "All N spare engine worker(s) are busy" tool error appears
          (not a silent hang).
20. In **Agent** mode toggle **BG** in the composer and send a task (e.g. *run a
    long analysis*), then click its **Background** pill in the timeline.
    - [ ] An output drawer opens under the pills and streams the task's lines
          (tool calls / assistant text) on a ~1s poll while it runs.
    - [ ] **Abort** in the drawer cancels the task; the pill turns to the
          aborted state and the drawer keeps the final lines.
    - [ ] Closing the drawer and reopening it still shows the retained output
          after the task has finished (ring buffer outlives the task).
21. In the composer, press **+ File** in the Attachments strip and pick a text
    file.
    - [ ] The file appears in the strip with its size and chunk count; asking
          the agent to *"search my attached files for X"* finds content in it.
    - [ ] Press **×** on the row - the entry disappears and a follow-up search
          no longer returns hits from that file.
22. In a named chat with several turns, hover an earlier message and press
    **Fork from here**.
    - [ ] A new chat opens immediately, showing the transcript up to and
          including that turn (and its reply).
    - [ ] The history list gains the new chat; the source chat is unchanged.
    - [ ] The fork button is absent on streaming messages and on the default
          (base) chat.
23. Ask mode hardening (P2.5): with a local model loaded, switch the composer
    to **Ask** and send a prompt like *"use write_file to create hello.txt"*.
    - [ ] The model may propose the tool, but the run never writes the file:
          the tool result in the trace reads "Ask mode forbids mutations".
    - [ ] Settings → Agent: enable **Ask uses chat completion**; the same
          prompt now returns a plain answer with no tool events at all.
    - [ ] Load a sub-3B local model, switch to **Agent** mode, type a prompt:
          the banner says Agent sending is disabled and pressing Enter shows
          an activity error instead of starting a run.
    - [ ] Switch to **Ask** on the same small model — sending works normally.

24. Workspace hooks (P3.1): in the workspace root create `.ai/hooks.json`:
    ```json
    {
      "hooks": {
        "session_start": [{ "command": "echo hooks-ready" }],
        "pre_tool_use": [
          { "command": "node -e \"const d=require('fs').readFileSync(0,'utf8');const j=JSON.parse(d);if(j.tool_name==='write_file')process.stdout.write(JSON.stringify({decision:'deny',reason:'hook blocked writes'}));else process.exit(0)\"" }
        ]
      }
    }
    ```
    - [ ] Start an Agent run → activity shows `Hook session_start ok — hooks-ready`
          and the run succeeds.
    - [ ] Ask the agent to create a file → the tool is denied before the policy
          gate; the activity shows `Hook pre_tool_use write_file deny — hook
          blocked writes`.
    - [ ] Delete `.ai/hooks.json` → the next run behaves normally (fail-open).

25. Agent automation API (P3.2): load a local model, open
    **Settings → LLM → Local model server**, start the server, then in a shell:
    ```sh
    curl -s http://127.0.0.1:8080/v1/models
    curl -s http://127.0.0.1:8080/v1/agent/tasks \
      -H "Content-Type: application/json" \
      -d '{"prompt":"list the files in the workspace","maxTokens":2048}'
    ```
    - [ ] `/v1/models` lists the loaded model; the task call returns
          `{"sessionId":<n>,"jobId":"job-<n>"}` immediately.
    - [ ] The run's editor activity shows tool steps (as if started in-app).
    - [ ] `curl -s http://127.0.0.1:8080/v1/agent/sessions/<n>/trace` returns a
          `trace` array with one entry per step.
    - [ ] **Test connection** in Settings reports the model count.

## 6. Terminal drawer (Phase 3)
12. On `/workspace` bottom of the editor pane click **Terminal**, then **Spawn**.
    - [ ] Prompt shows the workspace cwd; type `echo hello` + Enter → `hello` prints.
13. Run something streaming (e.g. `ping -n 2 localhost`) → output streams live.
14. Press **Close** (or leave the page) → process is killed (no orphan shells).

26. Terminal @mention → composer (P3.3): with output in the drawer, drag-select
    some lines, then press the header **Mention** button.
    - [ ] The composer draft gains an `@terminal` fenced block with the selected
          text (appended, not replacing an existing draft).

27. Push-to-talk dictation (P3.3; needs local whisper + ffmpeg): press and **hold**
    the 🎤 button while speaking, then release.
    - [ ] Transcribed text is appended to the composer when the mic is released.
    - [ ] Denying mic permission shows a "Microphone unavailable" activity error.
    - [ ] Right-click or press **Esc** while recording → "Dictation cancelled",
          nothing is inserted.

## 7. Policy editor (Phase 3)
15. Open **Security** page → Policy tab.
    - [ ] Rules table shows user rules; the red-zone banner is read-only.
16. Change default to **deny**, add a rule `execute_terminal_command` → **allow**
    with pattern `git status`, press **Save policy**.
    - [ ] "Saved" appears; on **Refresh** the values persist (`.ai/policy.json`).
    - [ ] The file on disk has NO `__red_zone__` entry.

## 8. Regression pass
- [ ] UI: `npm test -- --run` → 228 pass (23 files); `npx tsc --noEmit` clean.
- [ ] Root: `npm test -- --run` → 341 pass (38 files).
- [ ] `cargo check --message-format short` clean (4 pre-existing warnings); `cargo test --message-format short` (in `src-tauri/`) → 323 pass, 5 ignored.

## 9. Chat parity (P5)

### 9a. Rewind / undo (P5.1)
17. Ask the agent to edit a file, then finish the turn.
18. Click **Rewind** on that turn → choose **code + conversation**. A "Rewound …" activity entry appears; the file reverts and the turn is dropped.
19. Type `/undo` (or press `Esc` twice with the transcript focused) → the last exchange is reverted (code restored, message removed) with an "Undid last turn" entry.
20. On the latest turn click **Summarize from here** → earlier turns collapse into one summary message; activity logs "Summarized earlier turns to free context".

### 9b. Change summary & diff ergonomics (P5.2)
21. After a turn that edits files, the assistant turn shows a **changed-files pill** (`+A −D across N files`); expanding lists each path with a status chip and **open**.
22. On an inline diff block, **accept** / **reject** act on that file only (same path as the review panel).
23. Live tool badges show **duration**, an **exit** code when present, and a collapsible **args** preview.
24. **Retry** on an assistant turn re-runs its prompt; **Trace · N** expands the per-step table.

### 9c. Approvals & modes (P5.3)
25. Security → Policy: toggle **auto-approve** categories (read/edit/shell/git-write/mcp/browser/other) and save; a matching tool then runs without a prompt. `always_ask` tools (e.g. `download_file`) and red-zone operations still prompt.
26. Permission prompt → **Don't ask again** persists an allow rule for that command.
27. In the composer press **Shift+Tab** → mode cycles agent → plan → ask (skipped while typing in a field).
27a. The **Ask approval / Auto approve** dropdown sits directly beside the mode dropdown in the composer footer (not above the text) and is visible in every chat mode (Auto, Agent, Ask, Plan); switching it updates the value shown.
27b. Settings → Agent → **Decompose the goal first** on, then send *"hi"*.
    - [ ] The answer is a plain greeting; no *"Goal 1 / specific strategies"* template appears. The model may decline planning with `{"decision":"skip"}`; a weak model that emits prose instead is discarded and answered directly. Planning JSON is never streamed into the chat bubble.
27c. Switch the composer to **Plan** mode and send *"hi"*.
    - [ ] Same plain answer, and **no** Approve/Execute card appears. Only a parsed `{"decision":"plan",...}` verdict produces an approvable plan; the template above cannot.
27d. In **Plan** mode ask for a real multi-step change (e.g. add and verify a helper across two files).
    - [ ] A numbered plan rendered from the parsed subtasks is shown for approval; no raw JSON or model prose leaks into the bubble. Approving runs the execution turn; rejecting leaves files unchanged.

### 9d. Composer context & mentions (P5.4)
28. Type `@` in the composer → a file typeahead opens; arrows navigate, Enter/Tab inserts the path, Esc closes. `@codebase` / `@git` / `@terminal` / `@web` insert the special tokens.
29. In assistant prose, a `path:line` reference renders as a clickable link that opens the editor at that line.

### 9e. Transcript navigation & empty state (P5.5)
30. Press **Ctrl+F** in the chat → a search bar filters the transcript to matching turns; Enter / ↑ ↓ step through hits with a `n/m` count; Esc closes.
31. The welcome/empty state offers **workspace-aware suggestions** (based on the open file) plus keybinding hints.
32. While a run is active, a sticky **task checklist** shows above the transcript and hides when all todos complete.

### 9f. Run board & queue (P5.6)
33. With subagent / background runs active, click **Runs · N** → a 4-column board (Running / Waiting / Done / Failed) shows live cards; **abort** on a running background card works; ✕ hides it.
34. Queue a message while the agent is busy, then use **↑ / ↓** to reorder and **✎** to edit it inline; **Steer** / **✕** still work.

### 9g. Stop, pause/resume and live steering
35. Send a long prompt (or start a large prompt evaluation). While it works, press **Pause** (❚❚).
    - [ ] Streaming stops within one token/chunk; the button becomes **Resume** (▶), the stage row reads **Paused** with a `frozen` elapsed marker, and the timer stops advancing.
    - [ ] Press **Resume**; the same answer continues from the paused point (no new user turn, no restart), the previous stage label returns, and the parked time is excluded from the elapsed timer.
36. Press **Stop** while the run is paused.
    - [ ] The run ends immediately with `stop_reason: cancelled` / `outcome: interrupted`; the transcript shows **User cancelled.** once (partial output is kept), the activity log reads **User cancelled**, no later token is accepted, and a fresh send starts normally.
37. Start an agent-mode task that will take several steps. Submit a follow-up while it runs, then press **Steer** on the queued row.
    - [ ] The queue row disappears after `agent://steer-applied`, an activity line reads "Steering applied at step N", and the same event is written to the log (`agent.steer`) and loopback SSE feed. The injected user message appears in the run trace at the next step boundary and the agent responds to it.
    - [ ] Submitting steering after the run has finished is rejected ("No agent run is in progress") instead of silently dropping the message.
38. With the loopback API enabled, start `POST /v1/agent/tasks`, then call
    `POST /v1/agent/tasks/{id}/pause` and `/resume`.
    - [ ] Each returns `{ "sessionId": …, "paused": true|false }`; calling pause after completion returns `409`.

### 9h. AI workflows and workers (H1/H2)
39. Open **Agents → AI workflows & workers**, expand **Workflows**, create `release-prep` with a directive, an allowed tool list (`read_file_chars, run_tests`) and worker `review`, then save.
    - [ ] `.ai/workflows/release-prep.md` appears in the workspace with frontmatter and the directive as its body.
    - [ ] The composer's **Workflow** picker lists `/release-prep` immediately; no app restart is required.
40. In the composer choose **Workflow = release-prep**, keep **Chat mode = Agent**, and send a small verification goal.
    - [ ] The run trace/activity shows the workflow directive was applied; calls outside `allowedTools` are denied with a "workflow restriction" reason.
41. Delete the workflow from the manager.
    - [ ] The file is removed, the composer picker refreshes, and a saved run no longer pins the directive.
42. In **Agents → AI workflows & workers → Workers**, create `docs-scout` with brief, `read_file_chars, glob_search_codebase` tools, `maxSteps = 5`, and no model override; save.
    - [ ] `.ai/workers/docs-scout.md` contains the fields and body; the built-in `explore/implement/review/debug` rows are read-only.
43. Select **AI worker = docs-scout** in the composer and send a docs lookup task.
    - [ ] The worker brief is active for the turn, the run stops within 5 steps, and `task` with `subagentType: "docs-scout"` resolves instead of returning "unknown subagent".
44. Edit the worker to add a model override and save; then delete it.
    - [ ] The new override is used by a subsequent delegated `task`; after delete, the worker disappears from the catalog and picker.
45. Invoke a workflow as a one-shot slash command: `/release-prep verify the changelog`.
    - [ ] The chat shows only the goal as the user turn while the run uses the workflow directive and allow-list; entering `/release-prep` alone selects it and asks for a goal.
46. In the workflow editor switch **Visual graph**, add **Instruction**, **Worker** and **Tool** nodes, drag them, connect Start → Instruction → Worker → Tool → Report, fill each node's fields, and save as `graph-demo`.
    - [ ] Nodes/edges persist in `.ai/workflows/graph-demo.graph.json`; the Markdown body contains a numbered compiled directive; the workflow list shows the node count.
47. Select **Workflow = graph-demo** and send a small goal.
    - [ ] The run follows the compiled node order; a condition node's **YES**/**NO** paths appear by name in the directive and only the chosen path is described as active.
48. Reopen `graph-demo`, switch back to **Directive**, and save.
    - [ ] The `.graph.json` sidecar is removed and the workflow uses the plain directive again.
49. Trigger a policy **ask** and an `ask_question` during separate runs.
    - [ ] Each prompt appears inline at the end of the chat transcript, scrolls with messages, and never replaces the composer with a modal; the approval buttons/answer field work in place. The model is never taught a `<hitl_gate>` prose gate, so Auto approve cannot be overridden by model-generated approval text.

## 10. Tool coordination, timeouts and lazy MCP
49. Ask the agent *"list the files in the workspace"*.
    - [ ] The timeline shows `list_files` (not `list_dir`); the result lists file paths only, with no folder rows.
    - [ ] Asking to *"list directories"* still uses `list_dir` and shows folders with a trailing `/`.
50. With a multi-tool MCP server configured, ask the agent *"find an MCP tool that can <task> and use it"*.
    - [ ] `tool_search` appears in the timeline before the external call; only matching tools/schemas are returned, not the whole catalog.
    - [ ] The native `mcp__server__tool` call succeeds using the returned argument schema.
    - [ ] Settings → MCP shows a health chip (`✓ N tools` or the failure reason); the composer's MCP chip counts only healthy enabled tools.
51. Uncheck one tool in Settings → MCP, save, then ask for that tool again.
    - [ ] It no longer appears in `tool_search`; forcing a call returns a disabled/not-allowed error.
52. Point one MCP server at a stale command, press **Test**, then ask the agent to search it.
    - [ ] The row turns red with an error; `tool_search` reports that the server could not load instead of silently returning nothing.
53. Start a long shell/MCP call, then press **Stop** while it runs.
    - [ ] The tool event ends with an aborted/error status and no later result is delivered to the transcript.
    - [ ] A timed-out MCP call is removed from the cached connection set; the next `tool_search` reconnects.
    - [ ] `cargo test` covers the dispatcher's 300s ceiling; a manual 301s wait is not required for this pass.
53a. Ask the agent to *"read the file ..."* (generic `read_file` phrasing, no line range).
    - [ ] The timeline shows `read_file_chars` (or `read_file_range`), not an unknown-tool parse error.
    - [ ] A raw `{"type":"read_file","path":"..."}` call is accepted as the `read_file_chars` alias.

## 11. Codebase and context understanding
54. Send several turns and watch the composer context meter.
    - [ ] The meter advances with history/pinned buffers; `contextStatus()`'s breakdown colours correspond to the listed sections.
    - [ ] The meter refreshes after each prepared turn and after a stale-index rebuild.
55. Type `@src/main.rs#10-12` (or any real file and line range) in the composer.
    - [ ] The mention is accepted, only those lines are attached as context, and the chip opens the editor at line 10.
56. In a watched workspace, create/delete at least five files quickly.
    - [ ] The composer shows **Search index is stale (N paths changed)** with **Rebuild** / ✕.
    - [ ] **Rebuild** clears the notice, refreshes the header chip, and activity logs `Workspace index rebuilt`.
57. Switch workspaces, then run keyword and semantic searches.
    - [ ] Results come only from the new root; `semantic_search_codebase` uses the shared index instead of a fresh full-tree walk.
58. Start two background tasks and one `task` subagent, then click **Runs · N**.
    - [ ] A four-column board lists all three with live status; aborting a background card changes it to Failed/aborted; ✕ hides the board without stopping runs.

## 12. Automations / scheduler
59. Open **Settings → Automations** (or run `/automation`).
    - [ ] The summary shows total/enabled/unread/needs-attention/next-run counts.
60. Create an every-10-seconds prompt automation named `nightly-smoke` with prompt `list the files in the workspace`, leave **Enabled** checked, and save.
    - [ ] The row appears with a future **next** time; **Run now** fires immediately.
    - [ ] `automation://event` entries show `started` then `completed`, the result is marked unread, and `runCount` increments.
    - [ ] **Mark read** clears the dot; **Mark all read** clears all dots.
61. Create a shell automation with cwd set to the workspace.
    - [ ] Saving is rejected unless **I approve this command** is checked.
    - [ ] After approval, **Run now** records stdout/stderr, an exit code, and a `completed` or `failed` badge; a non-zero exit does not stop future runs.
62. Create a cron automation (`*/1 * * * *` or `0 9 * * 1-5`) and an `at` automation with a future `YYYY-MM-DDTHH:MM` value.
    - [ ] **next** is previewed in local time; invalid cron/past dates are rejected on save.
63. Restart the app.
    - [ ] All automations, enabled flags, next-run times, unread flags, and last outputs persist from `automations.json`.
64. Create an event automation named `build-finished`, then use **Fire an event** with that name.
    - [ ] The fire action reports how many automations matched and launches them.
64b. Create an event automation named `mcp.tool.done`, then run any MCP tool.
    - [ ] The completion event launches that automation without using **Fire an event**; `agent.done`, `workspace.changed` and `mcp.<tool>.done` work the same way.
    - [ ] An `automation://event` result does not recursively launch another event automation.
65. Point a prompt automation's workspace at a folder, delete that folder, and press **Run now**.
    - [ ] The run is marked `paused` with "Workspace no longer exists"; the app does not crash and other automations still tick.
66. Disable, edit, and delete the automations from the list.
    - [ ] Disabled rows stop firing; edits persist; delete removes the row and its persisted entry.

## 13. Loopback SSE lifecycle
67. Start the API server, `POST /v1/agent/tasks`, then connect to `GET /v1/agent/sessions/<id>/stream` with curl.
    - [ ] The stream emits `token`, step, subtask, tool, trace and prompt-eval payloads while the run works.
    - [ ] `job.updated` (status `running`), `step_started`/`step_completed` (with `durationMs`) and `tool_delta` arrive as structured JSON — no transcript parsing needed to count timed steps.
    - [ ] A `done` or `error` event is followed by `data: [DONE]`; the connection closes without waiting for the idle timeout.
68. Start a long-running task and list/cancel it from another client:
    ```sh
    curl -s http://127.0.0.1:8080/v1/agent/jobs
    curl -s -X POST http://127.0.0.1:8080/v1/agent/jobs/job-<n>/cancel
    # or: curl -s -X POST http://127.0.0.1:8080/v1/agent/sessions/<n>/interrupt
    ```
    - [ ] The job appears in `GET /v1/agent/jobs`; cancel emits `job.cancel` and a terminal `job.updated` and stops only that run.
    - [ ] `agent://bg-task-event` and a terminal `session` event reach the SSE feed; the stream closes on `aborted`.
    - [ ] An unrelated session keeps running after a targeted cancel.
69. Settings → Security → Security tab: set a loopback bearer token, restart the API server, then `curl -s http://127.0.0.1:8080/v1/models` without a header (401) and with `-H "Authorization: Bearer <token>"` (200).
    - [ ] The agent-card aliases are readable without a token and advertise `schemes: ["bearer"]`; no token value appears in app-data files or IPC responses.
70. Toggle **Privacy Mode** in Settings → Security and check the agent card with a token.
    - [ ] `capabilities.privacyMode` becomes `true` and hub/media/web/update extras stop making network requests; toggling back restores them after restart.
71. Ask the agent for a tool call with malformed JSON, e.g. a missing closing `]` in an argument array.
    - [ ] A common near-miss is repaired and the tool executes; a truly invalid call shows a `toolParseError` row naming the parameter instead of silent failure.
72. Propose an edit with three hunks, accept one hunk in the review panel, reject another, then restart the app.
    - [ ] Only the accepted hunk is applied; the rejected hunk stays rejected after restart; the third hunk remains pending.
73. Settings → Embedding: click **Browse…**, choose a folder containing GGUF models, then pick one from **Available models** and click **Load**. With pooling `auto` and context `2048`, click **Test embedding**.
    - [ ] The chosen folder's GGUF files are listed with sizes; selecting one fills the GGUF path. Non-GGUF files in the folder are not offered. A folder with no models shows a clear hint.
    - [ ] Status shows `llama.cpp`, the model's dimension and its pooling type; the test reports a normalized vector. Prefixes are empty by default; enter model-specific ones only if its documentation requires them.
    - [ ] `index_semantic_search` and `search_attached_files` now use neural reranking; unloading restores the keyword/hashed fallback without errors.
 74. Settings → Reasoning: with a model whose template exposes a reasoning switch, set Planner **On**, Editor/Autocomplete **Off**, click **Save modes**, then run an agent task and an inline completion.
    - [ ] The agent's rendered prompt ends with that template's enabled branch text; inline prompts end with its disabled branch (or the template default when unset). No marker is hardcoded in the app.
    - [ ] `settings.json` contains `roleThinking`; restarting the app preserves the modes, and choosing **Model default** removes that role's key. Fresh installs have no keys, so models decide by default.
    - [ ] Remote OpenAI-compatible requests get `chat_template_kwargs` only when the provider has **Endpoint accepts a reasoning switch** enabled; Anthropic endpoints and undeclared providers receive no such field.
    - [ ] A GGUF with no embedded template but a sibling `tokenizer.json` containing `chat_template` still renders requests in that template (log: `model.template`); a user override still wins.
    - [ ] Load `gemma-4-E4B-it-Q3_K_S.gguf` (its template uses Jinja macros) and send *"hi"*. The log's `prompt eval` must be hundreds of tokens, not 2: the system turn, the user turn, and `<|turn>model` come from the template's own markers, so the reply is a normal answer, not a bare-prompt completion.
 75. Settings → Providers: edit an OpenAI-compatible provider and set **Native tool calling** to **Off**, then run an agent task.
    - [ ] The request has no `tools` field; the model still receives tool instructions in the system prompt and its `<execute_tool>` output is parsed. **Auto** restores the protocol default, and Anthropic providers stay on the markdown protocol regardless of this setting.

## Known limits
- Visual workflows compile to a numbered directive and run on the existing sequential agent loop; the canvas does not yet evaluate branch conditions as separate runtime nodes or export Python/JSON specs.
- Terminal is line-oriented (no raw pty cursor control / no ANSI color parsing).
- Semantic search uses a keyword fallback unless a local embedding GGUF is loaded from Settings → Embedding; with a model loaded it uses hybrid keyword prefilter + neural rerank (cached per file).
- Per-hunk inline text editing in the diff panel is still not implemented: hunks can be accepted/rejected individually via `agent_apply_edit_hunks` / `agent_reject_edit_hunks`, but their text cannot be edited in place before applying. Branch alternatives are also out of scope.
- `agent://skills-changed` fires only from the skill command handlers (not from
  agent-tool writes); the Settings → Skills list refreshes on the DOM event.
