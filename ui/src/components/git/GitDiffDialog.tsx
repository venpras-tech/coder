import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { api } from "../../lib/ipc";
import DiffViewer from "../chat/DiffViewer";
import "./git.css";

export type GitDiffTarget =
  | { kind: "file"; path: string }
  | { kind: "commit"; hash: string; label?: string };

interface GitDiffDialogProps {
  root: string;
  target: GitDiffTarget;
  onClose: () => void;
}

/** Read-only unified diff viewer for a working-tree file or a commit. */
export default function GitDiffDialog({ root, target, onClose }: GitDiffDialogProps) {
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    let live = true;
    setLoading(true);
    setError("");
    setText("");
    const request =
      target.kind === "file"
        ? api.gitDiff(root, target.path)
        : api.gitCommitDiff(root, target.hash);
    request
      .then((value) => {
        if (live) setText(value ?? "");
      })
      .catch((err: unknown) => {
        if (live) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (live) setLoading(false);
      });
    return () => {
      live = false;
    };
  }, [root, target.kind, target.kind === "file" ? target.path : target.hash]);

  const label =
    target.kind === "file" ? target.path : (target.label || target.hash).slice(0, 80);
  const rel = target.kind === "file" ? target.path.replaceAll("\\", "/") : "";
  const openPath =
    target.kind === "file" && rel
      ? /^[A-Za-z]:/.test(rel) || rel.startsWith("/")
        ? rel
        : `${root.replace(/[/\\]+$/, "")}/${rel}`
      : undefined;

  return createPortal(
    <div
      className="git-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <section className="git-modal" role="dialog" aria-label="Git diff">
        <header className="git-modal-head">
          <div>
            <span className="git-modal-kicker">{target.kind === "file" ? "Working tree diff" : "Commit diff"}</span>
            <h2 title={label}>{label}</h2>
          </div>
          <button type="button" className="git-modal-close" onClick={onClose} aria-label="Close diff">
            ×
          </button>
        </header>
        <div className="git-modal-body">
          {loading ? (
            <div className="git-modal-note">Loading diff…</div>
          ) : error ? (
            <div className="git-modal-error">{error}</div>
          ) : text.trim() ? (
            <DiffViewer path={label} content={text} openPath={openPath} />
          ) : (
            <div className="git-modal-note">No differences.</div>
          )}
        </div>
      </section>
    </div>,
    document.body,
  );
}
