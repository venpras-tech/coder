import { useEffect, useMemo, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { listen } from "@tauri-apps/api/event";
import { useShell, useChat } from "../../context/AppContext";
import { useAgentStreamContext } from "../../context/AgentStreamContext";
import { api, isTauriRuntime, type GitStatus } from "../../lib/ipc";
import { parseChatSegments } from "../../lib/chatParse";
import "../git/git.css";
import "./chat.css";

interface ChangeRow {
  path: string;
  status?: string;
  insertions?: number;
  deletions?: number;
  pending?: boolean;
}

function normalize(path: string): string {
  return path.replaceAll("\\", "/").replace(/^\.\//, "");
}

/**
 * Compact "files changed" summary in chat, like Cursor / Claude Code. It uses
 * the workspace git status plus the diffs already emitted in this conversation
 * and pending edit proposals — no model-specific or project-specific logic.
 */
export default function WorkspaceChangesCard() {
  const { projectPath } = useShell();
  const { messages } = useChat();
  const { pendingEdits } = useAgentStreamContext();
  const location = useLocation();
  const navigate = useNavigate();
  const [status, setStatus] = useState<GitStatus | null>(null);
  const [open, setOpen] = useState(false);
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    if (!projectPath || !isTauriRuntime()) {
      setStatus(null);
      return;
    }
    let live = true;
    api
      .gitStatus(projectPath)
      .then((value) => {
        if (live) setStatus(value);
      })
      .catch(() => {
        if (live) setStatus(null);
      });
    return () => {
      live = false;
    };
  }, [projectPath, refresh, messages.length]);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    let unlisten: (() => void) | null = null;
    let disposed = false;
    void listen("workspace://file-changed", () => setRefresh((n) => n + 1)).then((fn) => {
      if (disposed) fn();
      else unlisten = fn;
    });
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  const chatPaths = useMemo(() => {
    const paths = new Set<string>();
    for (const message of messages) {
      for (const segment of parseChatSegments(message.content || "")) {
        if (segment.kind === "diff" && segment.path) paths.add(normalize(segment.path));
      }
    }
    return [...paths];
  }, [messages]);

  const pendingPaths = useMemo(() => {
    const paths = new Set<string>();
    for (const group of pendingEdits) {
      for (const edit of group.edits) {
        if (edit.path && edit.status !== "rejected") paths.add(normalize(edit.path));
      }
    }
    return [...paths];
  }, [pendingEdits]);

  const rows = useMemo(() => {
    const byPath = new Map<string, ChangeRow>();
    for (const file of status?.files ?? []) {
      byPath.set(normalize(file.path), {
        path: file.path,
        status: file.status,
        insertions: file.insertions,
        deletions: file.deletions,
      });
    }
    for (const path of [...chatPaths, ...pendingPaths]) {
      const key = normalize(path);
      const existing = byPath.get(key);
      if (existing) existing.pending = pendingPaths.includes(key);
      else byPath.set(key, { path, pending: pendingPaths.includes(key) });
    }
    return [...byPath.values()];
  }, [status, chatPaths, pendingPaths]);

  const additions = rows.reduce((n, row) => n + Math.max(0, row.insertions ?? 0), 0);
  const deletions = rows.reduce((n, row) => n + Math.max(0, row.deletions ?? 0), 0);
  if (rows.length === 0) return null;

  const openDiff = (path: string) => {
    if (location.pathname === "/workspace") {
      window.dispatchEvent(new CustomEvent("vencoder-open-diff", { detail: { path } }));
    } else {
      navigate(`/workspace?diff=${encodeURIComponent(path)}`);
    }
  };

  return (
    <section className="chat-changes-card" aria-label="File modifications">
      <div className="chat-changes-head-row">
        <button
          type="button"
          className="chat-changes-head"
          onClick={() => setOpen((value) => !value)}
          aria-expanded={open}
          title={open ? "Hide changed files" : "Show changed files"}
        >
          <span className="chat-changes-glyph" aria-hidden="true">M</span>
          <span className="chat-changes-title">Changes</span>
          <span className="chat-changes-count">
            {rows.length} file{rows.length === 1 ? "" : "s"}
          </span>
          {additions + deletions > 0 ? (
            <span className="chat-changes-stats">
              <span className="git-add">+{additions}</span>
              <span className="git-del">−{deletions}</span>
            </span>
          ) : null}
          {status?.branch ? <span className="chat-changes-branch">{status.branch}</span> : null}
          <span className={`chat-changes-chevron${open ? " open" : ""}`} aria-hidden="true">▸</span>
        </button>
        <button
          type="button"
          className="chat-changes-refresh"
          onClick={() => setRefresh((n) => n + 1)}
          title="Refresh file changes"
          disabled={!projectPath || !isTauriRuntime()}
        >
          ↻
        </button>
      </div>
      {open ? (
        <div className="chat-changes-body">
          {rows.slice(0, 12).map((row) => (
            <button
              key={normalize(row.path)}
              type="button"
              className="chat-changes-file"
              onClick={() => openDiff(row.path)}
              title={`${row.path} — click to view diff`}
            >
              {row.status ? (
                <span className={`git-file-status git-status-${row.status}`}>
                  {row.status.slice(0, 2).toUpperCase()}
                </span>
              ) : (
                <span className="chat-changes-dot" aria-hidden="true" />
              )}
              <span className="chat-changes-path">{row.path}</span>
              {row.pending ? <span className="chat-changes-pending">review</span> : null}
              <span className="git-file-stats">
                {row.insertions ? <span className="git-add">+{row.insertions}</span> : null}
                {row.deletions ? <span className="git-del">−{row.deletions}</span> : null}
              </span>
            </button>
          ))}
          {rows.length > 12 ? (
            <div className="chat-changes-more">+{rows.length - 12} more in Source Control</div>
          ) : null}
          {!status ? (
            <div className="chat-changes-hint">Working-tree stats appear when the workspace is a git repository.</div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
