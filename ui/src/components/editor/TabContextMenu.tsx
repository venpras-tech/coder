import { useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { api } from "../../lib/ipc";
import "./editor.css";

function baseName(path: string): string {
  return path.split(/[/\\]/).pop() || path;
}

interface TabContextMenuProps {
  path: string;
  tabs: string[];
  x: number;
  y: number;
  onClose: () => void;
  onSelect: (path: string) => void;
  onCloseTab: (path: string) => void;
  onCloseTabs: (paths: string[]) => void;
}

/**
 * Right-click actions for an open editor tab. Uses the explorer context-menu
 * styles so both menus feel like the same desktop UI.
 */
export default function TabContextMenu({
  path,
  tabs,
  x,
  y,
  onClose,
  onSelect,
  onCloseTab,
  onCloseTabs,
}: TabContextMenuProps) {
  const boxRef = useRef<HTMLDivElement>(null);
  const index = tabs.indexOf(path);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) onClose();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    const onBlur = () => onClose();
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("blur", onBlur);
    };
  }, [onClose]);

  const run = (fn: () => void) => {
    fn();
    onClose();
  };

  const item = (label: string, onClick: () => void, disabled = false, hint?: string) => (
    <button
      type="button"
      className="ftctx-item"
      disabled={disabled}
      onClick={(e) => {
        e.stopPropagation();
        run(onClick);
      }}
    >
      <span>{label}</span>
      {hint ? <span className="ftctx-hint">{hint}</span> : null}
    </button>
  );

  const left = Math.max(4, Math.min(x, window.innerWidth - 232));
  const top = Math.max(4, Math.min(y, window.innerHeight - 280));

  return createPortal(
    <div className="ftctx-root" ref={boxRef} style={{ left, top }} role="menu">
      <div className="ftctx-menu">
        <div className="ftctx-menu-title" title={path}>
          {baseName(path)}
        </div>
        {item("Close", () => onCloseTab(path))}
        {item(
          "Close Others",
          () => onCloseTabs(tabs.filter((p) => p !== path)),
          tabs.length <= 1,
        )}
        <div className="ftctx-sep" />
        {item("Close to the Left", () => onCloseTabs(tabs.slice(0, index)), index <= 0)}
        {item(
          "Close to the Right",
          () => onCloseTabs(tabs.slice(index + 1)),
          index < 0 || index >= tabs.length - 1,
        )}
        <div className="ftctx-sep" />
        {item("Close All", () => onCloseTabs([...tabs]))}
        <div className="ftctx-sep" />
        {item("Select", () => onSelect(path))}
        {item("Copy Path", () => {
          void navigator.clipboard?.writeText(path);
        })}
        {item("Reveal in File Explorer", () => {
          void api.revealWorkspacePath(path).catch(() => undefined);
        })}
      </div>
    </div>,
    document.body,
  );
}
