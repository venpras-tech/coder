import { api, isTauriRuntime, type ImageAttachment } from "./ipc";
import { buildContext, type PastChatRef } from "./contextSections";
import type { ComposerAttachment } from "./composerAttachments";
import type { ActiveFileBuffer, ContextState } from "../context/types";
import {
  choosePromptProfile,
  isAgentCapableLocalModel as isCapableWithHardware,
  type PromptHardware,
} from "./promptProfile";

export { choosePromptProfile };
export type { PromptHardware };

export const COMPACT_AGENT_SYSTEM_PROMPT = `You are a coding assistant in the user's workspace. Answer questions in plain text; use tools only when the user asks you to change, run, or inspect something.

Rules:
- Emit tools as <execute_tool>{"type":"tool_name",...}</execute_tool> (one JSON object per block, camelCase fields).
- Never invent tool output. Do not write lines like Response: or pretend a command ran.
- Only act on the user's actual message. Do not delete, push, or overwrite unless they explicitly asked.
- Decide from the request itself: answer in plain text when no action or external fact is needed; call a tool only when the request depends on workspace evidence or current information.
- Choose a tool from its described capability: workspace search for project files; web_search for current/external facts not in the conversation; web_extract to read a source and cite it. Answer stable or already-available facts directly.
- For "list files" / "show files" / "find files anywhere" requests, call list_files; it searches recursively by default and omits folders. Use list_dir for immediate entries including folders, or recursive:false for the current folder only.
- If a binary is missing, call check_binary then install_package (dryRun:true first). Use run_script for inline PowerShell/Bash scripts and update_mcp_server to patch MCP servers.
- There is no read_file tool. Use read_file_range (known line span), read_file_chars (offset/limit), or view_file_structure (symbol map) instead.

Flow when action is needed: list_files / list_dir / read_file_range / read_file_chars / search_file_contents → write_file or apply_file_diff → run_tests or execute_terminal_command.`;

const ASK_MODE_APPEND = `

## Active mode: ask
You are in READ-ONLY mode. Investigate the codebase, answer the user's question, and propose changes — but do NOT modify any files and do NOT run mutating commands. Use read/search tools only when you need workspace evidence; for general questions, answer directly in plain text.`;

export function isAgentCapableLocalModel(
  nParams?: number,
  hardware?: PromptHardware,
): boolean {
  return isCapableWithHardware(nParams, hardware);
}

export function buildSystemPrompt(
  uiMode: string,
  _nParams?: number,
  _hardware?: PromptHardware,
): string {
  const base = COMPACT_AGENT_SYSTEM_PROMPT;
  if (uiMode === "ask") {
    return `${base}${ASK_MODE_APPEND}`;
  }
  return base;
}

/** Cached hardware probe: one `system_info` call per webview session. */
let hardwareProbe: Promise<PromptHardware | null> | null = null;

export function loadPromptHardware(): Promise<PromptHardware | null> {
  hardwareProbe ??= api
    .systemInfo()
    .then((info) => ({
      totalRamGb: info.totalRamGb,
      availableRamGb: info.availableRamGb,
      gpuEnabled: info.gpuEnabled,
    }))
    .catch(() => null);
  return hardwareProbe;
}

export function backendAgentMode(uiMode: string): string | undefined {
  if (uiMode === "ask") return "ask";
  return undefined;
}

/** Catalog breadth sent to the backend. The backend owns the actual tool list,
 *  so this only names the profile; unknown modes fall back to the core set. */
export function catalogProfileFor(uiMode: string): string {
  if (uiMode === "ask") return "ask";
  if (uiMode === "plan") return "plan";
  return "agent";
}

export interface PrepareAgentTurnOptions {
  uiMode: string;
  userText: string;
  projectPath: string;
  contextPaths: string[];
  contextState: ContextState;
  activeFile: ActiveFileBuffer | null;
  pastChats?: PastChatRef[];
  /** Files/images pasted or dropped into the chat composer. */
  attachments?: ComposerAttachment[];
  nParams?: number;
  /** Detected hardware; probed once per session when omitted. */
  hardware?: PromptHardware | null;
  pickWorkspace: () => Promise<string | null>;
  /** Most recently opened folders — used when no workspace is selected yet. */
  recentProjectPaths?: string[];
}

export interface PreparedTurn {
  workspace: string;
  /** Vision attachments derived from the context chips. */
  images: ImageAttachment[];
}

/**
 * Sync the backend `ContextManager` with everything the agent needs for this
 * turn, then return the resolved workspace root and any image attachments.
 *
 * Order matters: the system prompt and file buffer are *pinned* (never
 * evicted), the user turn is *evictable*, so it is pushed last.
 */
export async function prepareAgentTurn(opts: PrepareAgentTurnOptions): Promise<PreparedTurn> {
  if (!isTauriRuntime()) {
    throw new Error("Agent runs require the desktop app.");
  }
  let workspace = opts.projectPath.trim();
  if (!workspace) {
    const recent = (opts.recentProjectPaths ?? [])
      .map((p) => p.trim())
      .find((p) => p.length > 0);
    if (recent) workspace = recent;
  }
  if (!workspace) {
    workspace = (await opts.pickWorkspace())?.trim() ?? "";
  }
  if (!workspace) {
    throw new Error("Choose a project folder first — the agent needs a workspace to read and edit files.");
  }
  await api.agentSetWorkspace(workspace);

  const context = await buildContext({
    contextPaths: opts.contextPaths,
    contextState: opts.contextState,
    projectPath: workspace,
    activeFile: opts.activeFile,
    pastChats: opts.pastChats,
    attachments: opts.attachments,
  });

  const systemPrompt = [
    buildSystemPrompt(opts.uiMode, opts.nParams, opts.hardware ?? (await loadPromptHardware()) ?? undefined),
    ...context.promptSections,
  ]
    .filter(Boolean)
    .join("\n\n");
  await api.contextSetSystemPrompt(
    systemPrompt,
    true,
    catalogProfileFor(opts.uiMode),
  );
  await api.contextSetFileBuffer(context.buffer);
  await api.contextPushTurn("user", opts.userText);
  return { workspace, images: context.images };
}
