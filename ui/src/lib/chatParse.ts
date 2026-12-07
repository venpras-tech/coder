export type ChatSegment =
  | { kind: "text"; text: string }
  | { kind: "reasoning"; text: string }
  | {
      kind: "tool";
      name: string;
      status: string;
      text: string;
      durationMs?: number;
      exitCode?: number;
      args?: string;
      callId?: string;
    }
  | { kind: "diff"; path: string; text: string }
  | { kind: "gate"; reason: string; text: string };

const TAG_NAMES = "agent_thought|tool_call|hitl_gate|diff";

function parseAttrs(raw: string): Record<string, string> {
  const out: Record<string, string> = {};
  const re = /(\w[\w-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(raw))) out[m[1].toLowerCase()] = m[2] ?? m[3] ?? m[4] ?? "";
  return out;
}

const SEGMENT_RE = new RegExp(
  `<(${TAG_NAMES})([\\s\\S]*?)>([\\s\\S]*?)(?:<\\/\\1>|$)`,
  "g",
);

const CACHE_MAX = 256;
const cache = new Map<string, ChatSegment[]>();

export function parseChatSegments(content: string): ChatSegment[] {
  const hit = cache.get(content);
  if (hit) return hit;
  const segments = parseChatSegmentsUncached(content);
  cache.set(content, segments);
  if (cache.size > CACHE_MAX) {
    const oldest = cache.keys().next().value;
    if (oldest !== undefined) cache.delete(oldest);
  }
  return segments;
}

function parseChatSegmentsUncached(content: string): ChatSegment[] {
  const segments: ChatSegment[] = [];
  // `<execute_tool>` is a transport protocol marker for the backend dispatcher,
  // not chat content. Hide it from segmented rendering (including unfinished
  // streamed blocks) so raw JSON never leaks into the transcript.
  const visible = stripProtocolTags(content);
  let cursor = 0;
  for (const m of visible.matchAll(SEGMENT_RE)) {
    const index = m.index ?? 0;
    if (index > cursor) {
      segments.push({ kind: "text", text: visible.slice(cursor, index) });
    }
    const tag = m[1];
    const attrs = parseAttrs(m[2] ?? "");
    const inner = (m[3] ?? "").trim();
    cursor = index + m[0].length;
    if (tag === "agent_thought") {
      segments.push({ kind: "reasoning", text: inner });
    } else if (tag === "tool_call") {
      const dur = attrs.durationms ?? attrs.duration ?? attrs.ms;
      const exit = attrs.exitcode ?? attrs.exit;
      const durationMs = dur != null && dur !== "" ? Number(dur) : undefined;
      const exitCode = exit != null && exit !== "" ? Number(exit) : undefined;
      segments.push({
        kind: "tool",
        name: attrs.name || "tool",
        status: attrs.status || (inner ? "success" : "running"),
        text: inner || attrs.detail || "",
        durationMs: Number.isFinite(durationMs) ? durationMs : undefined,
        exitCode: Number.isFinite(exitCode) ? exitCode : undefined,
        args: attrs.args || attrs.detail || undefined,
        callId: attrs.callid || undefined,
      });
    } else if (tag === "diff") {
      segments.push({ kind: "diff", path: attrs.path || "", text: inner });
    } else {
      segments.push({ kind: "gate", reason: attrs.reason || inner, text: inner });
    }
  }
  if (cursor < visible.length) {
    segments.push({ kind: "text", text: visible.slice(cursor) });
  }
  return segments;
}

// Closed tags strip wholesale; an unclosed trailing tag strips to end of
// stream (streaming tail cleanup).
const STRIP_RE = new RegExp(
  `<(${TAG_NAMES})[\\s\\S]*?<\\/\\1>|<(${TAG_NAMES})[\\s\\S]*$`,
  "g",
);

const EXECUTE_TOOL_RE =
  /<execute_tool>[\s\S]*?<\/execute_tool>|<execute_tool>[\s\S]*$/gi;

// Some GGUF templates emit the legacy `call:` wire format instead of the
// `<execute_tool>` JSON blocks the UI knows how to hide. The backend recovers
// these calls; strip the raw markup here so it never leaks into the transcript.
// Anchored so prose containing `call:name{}` stays visible.
const LEGACY_CALL_RE =
  /^[ \t]*(?:<\|tool_call\>[ \t]*)?call:[A-Za-z0-9_]+\{[^\n]*\}[ \t]*$/gim;

// Some GGUF chat templates emit raw `<think>` blocks even when the app did not
// request reasoning. They are transport markup, not answer text.
const THINK_RE =
  /<think>[\s\S]*?<\/think>|<thinking>[\s\S]*?<\/thinking>|<think>[\s\S]*$|<thinking>[\s\S]*$/gi;

export function stripExecuteToolTags(content: string): string {
  return content
    .replace(EXECUTE_TOOL_RE, "")
    .replace(LEGACY_CALL_RE, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/** Strip backend/protocol markup that must never be shown as chat text. */
export function stripProtocolTags(content: string): string {
  return stripExecuteToolTags(content)
    .replace(THINK_RE, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export function stripChatTags(content: string): string {
  return stripProtocolTags(content.replace(STRIP_RE, ""));
}

function escAttr(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/"/g, "&quot;");
}

function escBody(s: string): string {
  // Only the terminator needs escaping: a literal `<` in shell output or a
  // script body must stay readable inside the card.
  return s
    .replace(/<\/tool_call>/gi, "&lt;/tool_call>")
    .replace(/<\/execute_tool>/gi, "&lt;/execute_tool>");
}

/** Build a transcript `<diff>` block for the chat diff viewer. */
export function formatDiffTag(path: string, diff: string): string {
  const body = diff.replace(/<\/diff>/gi, "&lt;/diff>");
  return `<diff path="${escAttr(path)}">${body}</diff>`;
}

export function formatToolCallTag(input: {
  id: string;
  tool: string;
  status: string;
  summary?: string;
  output?: string;
  detail?: string;
  durationMs?: number;
  exitCode?: number;
}): string {
  const status =
    input.status === "done"
      ? "success"
      : input.status === "error"
        ? "error"
        : input.status;
  const body =
    (input.output || input.detail || "").trim() ||
    (status === "error" ? input.detail || input.summary || "Tool failed" : input.summary || "");
  const attrs = [
    `name="${escAttr(input.tool)}"`,
    `status="${escAttr(status)}"`,
    `callId="${escAttr(input.id)}"`,
  ];
  if (input.durationMs != null) attrs.push(`durationMs="${input.durationMs}"`);
  if (input.exitCode != null) attrs.push(`exitCode="${input.exitCode}"`);
  if (input.summary) attrs.push(`args="${escAttr(input.summary)}"`);
  if (input.detail) attrs.push(`detail="${escAttr(input.detail)}"`);
  const displayBody =
    body ||
    (input.summary && (input.output || input.detail)
      ? `${input.summary}\n\n${(input.output || input.detail || "").trim()}`
      : "");
  return `<tool_call ${attrs.join(" ")}>${escBody(displayBody || body)}</tool_call>`;
}

const ANCHORED_TAG_RE = /<(tool_call|diff)\b[^>]*>[\s\S]*?<\/\1>/g;

/**
 * Re-attach tool/diff cards that were appended to the transcript while the
 * model was still streaming. Token deltas replace the whole message body, so
 * without this the cards vanish on the next token and never reach the final
 * message (the live tool list is only a transient overlay).
 */
export function mergeStreamWithAnchoredTags(previous: string, streamed: string): string {
  const tags = previous.match(ANCHORED_TAG_RE);
  if (!tags?.length) return streamed;
  const missing = tags.filter((tag) => !streamed.includes(tag));
  if (!missing.length) return streamed;
  return streamed ? `${streamed}\n\n${missing.join("\n\n")}` : missing.join("\n\n");
}

const TOOL_CALL_BY_ID_RE = (id: string) =>
  new RegExp(`<tool_call\\b[^>]*callId="${id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"[^>]*>[\\s\\S]*?</tool_call>`, "g");

export function upsertToolCallInContent(
  content: string,
  tag: string,
  callId: string,
): string {
  const base = stripExecuteToolTags(content);
  const re = TOOL_CALL_BY_ID_RE(callId);
  if (re.test(base)) {
    return base.replace(re, tag);
  }
  return base ? `${base}\n\n${tag}` : tag;
}