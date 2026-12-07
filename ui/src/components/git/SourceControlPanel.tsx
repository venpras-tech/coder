import { useCallback, useEffect, useState } from "react";
import { api, type GitCommit, type GitFileChange, type GitStatus } from "../../lib/ipc";
import "./git.css";

interface SourceControlPanelProps {
  root: string | null;
  refreshSignal?: number;
  onOpenFile: (path: string) => void;
  onOpenCommit: (hash: string, subject: string) => void;
}

function baseName(path: string): string {
  return path.replaceAll("\\", "/").split("/").pop() || path;
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Read-only VSCode-style Source Control view: working-tree changes + history. */
export default function SourceControlPanel({
  root,
  refreshSignal = 0,
  onOpenFile,
  onOpenCommit,
}: SourceControlPanelProps) {
  const [tab, setTab] = useState<"changes" | "history">("changes");
  const [status, setStatus] = useState<GitStatus | null>(null);
  const [commits, setCommits] = useState<GitCommit[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    if (!root) {
      setStatus(null);
      setCommits([]);
      setError("Open a workspace folder to inspect git changes.");
      return;
    }
    setBusy(true);
    setError("");
    const [statusResult, historyResult] = await Promise.allSettled([
      api.gitStatus(root),
      api.gitHistory(root, 40),
    ]);
    if (statusResult.status === "fulfilled") setStatus(statusResult.value);
    else {
      setStatus(null);
      setError(errorMessage(statusResult.reason));
    }
    if (historyResult.status === "fulfilled") setCommits(historyResult.value);
    else setCommits([]);
    setBusy(false);
  }, [root]);

  useEffect(() => {
    void load();
  }, [load, refreshSignal]);

  const changes = status?.files ?? [];
  const additions = changes.reduce((n, f) => n + Math.max(0, f.insertions), 0);
  const deletions = changes.reduce((n, f) => n + Math.max(0, f.deletions), 0);

  const row = (file: GitFileChange) => (
    <button
      key={`${file.staged ? "s" : "u"}:${file.path}`}
      type="button"
      className="git-file-row"
      onClick={() => onOpenFile(file.path)}
      title={`${file.path} — click to view diff`}
    >
      <span className={`git-file-status git-status-${file.status}`}>{file.status.slice(0, 2).toUpperCase()}</span>
      <span className="git-file-name">{baseName(file.path)}</span>
      {file.staged ? <span className="git-file-staged" title="Staged">S</span> : null}
      <span className="git-file-stats">
        {file.insertions > 0 ? <span className="git-add">+{file.insertions}</span> : null}
        {file.deletions > 0 ? <span className="git-del">−{file.deletions}</span> : null}
      </span>
    </button>
  );

  return (
    <div className="git-panel">
      <div className="git-panel-tabs">
        <button
          type="button"
          className={tab === "changes" ? "active" : ""}
          onClick={() => setTab("changes")}
        >
          Changes {changes.length > 0 ? <span className="git-count">{changes.length}</span> : null}
        </button>
        <button
          type="button"
          className={tab === "history" ? "active" : ""}
          onClick={() => setTab("history")}
        >
          History
        </button>
        <button
          type="button"
          className="git-refresh"
          onClick={() => void load()}
          disabled={busy || !root}
          title="Refresh git status and history"
        >
          {busy ? "…" : "↻"}
        </button>
      </div>

      {error ? <div className="git-panel-error">{error}</div> : null}

      {tab === "changes" ? (
        <div className="git-panel-body">
          {status ? (
            <div className="git-branch">
              <span className="git-branch-name" title="Current branch">
                {status.branch ?? "detached HEAD"}
              </span>
              {status.ahead > 0 ? <span title="Commits ahead">↑{status.ahead}</span> : null}
              {status.behind > 0 ? <span title="Commits behind">↓{status.behind}</span> : null}
              <span className="git-branch-stats">
                <span className="git-add">+{additions}</span>
                <span className="git-del">−{deletions}</span>
              </span>
            </div>
          ) : null}
          {changes.length === 0 ? (
            <div className="git-panel-empty">No working-tree changes.</div>
          ) : (
            changes.map(row)
          )}
        </div>
      ) : (
        <div className="git-panel-body">
          {commits.length === 0 ? (
            <div className="git-panel-empty">No commits found.</div>
          ) : (
            commits.map((c) => (
              <button
                key={c.hash}
                type="button"
                className="git-commit-row"
                onClick={() => onOpenCommit(c.hash, c.subject)}
                title={`${c.hash}\n${c.author} · ${c.date}`}
              >
                <span className="git-commit-hash">{c.shortHash}</span>
                <span className="git-commit-subject">{c.subject}</span>
                <span className="git-commit-meta">{c.author}</span>
              </button>
            ))
          )}
        </div>
      )}
    </div>
  );
}
