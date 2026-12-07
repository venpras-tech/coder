import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api } from "../../lib/ipc";

export interface FileActionTarget {
  path: string;
  name: string;
  isDir: boolean;
}

interface FileContextMenuProps {
  root: string;
  target: FileActionTarget | null;
  x: number;
  y: number;
  onClose: () => void;
  onChanged: () => void;
  onOpen: (path: string) => void;
  onAddContext?: (relativePath: string) => void;
}

/** Stays across menu instances, just like a desktop file manager clipboard. */
let fileClipboard: { source: string; cut: boolean } | null = null;

function normalize(path: string): string {
  return path.replaceAll("\\", "/").replace(/\/+$/, "");
}

export function relativeTo(root: string, path: string): string | null {
  const base = normalize(root);
  const target = normalize(path);
  const lowerBase = base.toLowerCase();
  const lowerTarget = target.toLowerCase();
  if (lowerTarget === lowerBase) return null;
  if (lowerTarget.startsWith(`${lowerBase}/`)) return target.slice(base.length + 1);
  return null;
}

export function parentOf(root: string, path: string): string {
  const rel = relativeTo(root, path);
  if (!rel) return normalize(root);
  const parts = rel.split("/");
  parts.pop();
  return parts.length ? `${normalize(root)}/${parts.join("/")}` : normalize(root);
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

type DialogAction = "newFile" | "newFolder" | "rename" | "delete";
interface DialogState {
  action: DialogAction;
  title: string;
  value: string;
}

/**
 * VSCode-style context menu for the workspace explorer. Every mutation goes
 * through a backend command that validates the path against the workspace root;
 * the UI never concatenates shell commands or guesses a model/tool format.
 */
export default function FileContextMenu({
  root,
  target,
  x,
  y,
  onClose,
  onChanged,
  onOpen,
  onAddContext,
}: FileContextMenuProps) {
  const [dialog, setDialog] = useState<DialogState | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) onClose();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [onClose]);

  const run = async (fn: () => Promise<unknown>) => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await fn();
      onChanged();
      onClose();
    } catch (err) {
      setError(errorMessage(err));
      setBusy(false);
    }
  };

  const createIn = (isDir: boolean) => {
    setDialog({
      action: isDir ? "newFolder" : "newFile",
      title: isDir ? "New folder" : "New file",
      value: "",
    });
    setError("");
  };

  const submitDialog = () => {
    if (!dialog || busy) return;
    const value = dialog.value.trim();
    if (!value) return;
    if (dialog.action === "delete" && target) {
      void run(() => api.deleteWorkspaceEntry(root, target.path));
      return;
    }
    if (dialog.action === "rename" && target) {
      void run(() => api.renameWorkspaceEntry(root, target.path, value));
      return;
    }
    if (dialog.action === "newFile" || dialog.action === "newFolder") {
      const parent = target?.isDir ? target.path : target ? parentOf(root, target.path) : normalize(root);
      const parentRel = relativeTo(root, parent);
      void run(() => api.createWorkspaceEntry(root, parentRel, value, dialog.action === "newFolder"));
    }
  };

  const pasteInto = () => {
    if (!fileClipboard) return;
    const parent = target?.isDir ? target.path : target ? parentOf(root, target.path) : normalize(root);
    const parentRel = relativeTo(root, parent);
    const item = fileClipboard;
    void run(async () => {
      if (item.cut) await api.moveWorkspaceEntry(root, item.source, parentRel);
      else await api.copyWorkspaceEntry(root, item.source, parentRel);
      fileClipboard = null;
    });
  };

  const item = (label: string, onClick: () => void, disabled = false, hint?: string) => (
    <button
      type="button"
      className="ftctx-item"
      disabled={disabled || busy}
      onClick={(e) => {
        e.stopPropagation();
        onClick();
      }}
    >
      <span>{label}</span>
      {hint ? <span className="ftctx-hint">{hint}</span> : null}
    </button>
  );

  const left = Math.max(4, Math.min(x, window.innerWidth - 232));
  const top = Math.max(4, Math.min(y, window.innerHeight - 380));

  return createPortal(
    <div className="ftctx-root" ref={boxRef} style={{ left, top }} role="menu">
      {dialog ? (
        <div className="ftctx-dialog">
          <div className="ftctx-dialog-title">{dialog.title}</div>
          {dialog.action === "delete" ? (
            <p className="ftctx-dialog-text">
              Permanently delete <strong>{target?.name}</strong>
              {target?.isDir ? " and everything inside it" : ""}?
            </p>
          ) : (
            <input
              className="ftctx-input"
              autoFocus
              value={dialog.value}
              placeholder="Name"
              onChange={(e) => setDialog({ ...dialog, value: e.target.value })}
              onKeyDown={(e) => {
                if (e.key === "Enter") submitDialog();
                if (e.key === "Escape") setDialog(null);
              }}
              aria-label={dialog.title}
            />
          )}
          {error ? <div className="ftctx-error">{error}</div> : null}
          <div className="ftctx-dialog-actions">
            <button type="button" className="ftctx-btn primary" disabled={busy} onClick={submitDialog}>
              {busy ? "Working…" : dialog.action === "delete" ? "Delete" : dialog.action === "rename" ? "Rename" : "Create"}
            </button>
            <button type="button" className="ftctx-btn" onClick={() => setDialog(null)}>
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <div className="ftctx-menu">
          {target && !target.isDir
            ? item("Open", () => {
                onOpen(target.path);
                onClose();
              })
            : null}
          {item("New File…", () => createIn(false))}
          {item("New Folder…", () => createIn(true))}
          {target ? (
            <>
              <div className="ftctx-sep" />
              {item("Rename…", () =>
                setDialog({ action: "rename", title: "Rename", value: target.name }),
              )}
              {item("Duplicate", () =>
                void run(() => api.duplicateWorkspaceEntry(root, target.path)),
              )}
              {item("Copy", () => {
                fileClipboard = { source: target.path, cut: false };
                onClose();
              })}
              {item("Cut", () => {
                fileClipboard = { source: target.path, cut: true };
                onClose();
              }, false, "move on paste")}
            </>
          ) : null}
          {item("Paste", () => pasteInto(), !fileClipboard)}
          {target ? (
            <>
              <div className="ftctx-sep" />
              {item("Copy Path", () => {
                void navigator.clipboard?.writeText(target.path);
                onClose();
              })}
              {item("Reveal in File Explorer", () =>
                void run(() => api.revealWorkspacePath(target.path)),
              )}
              {onAddContext && !target.isDir
                ? item("Add to chat context", () => {
                    const rel = relativeTo(root, target.path);
                    if (rel) onAddContext(rel);
                    onClose();
                  })
                : null}
              <div className="ftctx-sep" />
              {item("Delete…", () =>
                setDialog({ action: "delete", title: "Delete", value: target.name }),
              )}
            </>
          ) : null}
          {error ? <div className="ftctx-error">{error}</div> : null}
        </div>
      )}
    </div>,
    document.body,
  );
}
