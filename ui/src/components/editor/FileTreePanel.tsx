import { useCallback, useEffect, useState } from "react";
import { useShell } from "../../context/AppContext";
import { api, isTauriRuntime, type IndexSearchHit } from "../../lib/ipc";
import FileContextMenu, { type FileActionTarget } from "./FileContextMenu";
import "./editor.css";

interface FsEntry {
  name: string;
  path: string;
  isDir: boolean;
}

interface FileTreePanelProps {
  projectPath: string | null;
  selectedPath: string | null;
  onSelect: (path: string) => void;
  refreshSignal?: number;
  /** Relative paths from `workspace://file-changed` — refresh only affected folders. */
  changedPaths?: string[];
  /** Open a search hit in-place (the same editor pane) at its line; falls back to `onSelect`. */
  onOpenHit?: (path: string, line: number) => void;
  onOpenFolder?: () => void;
  onAddContext?: (relativePath: string) => void;
  /** Called after a create/rename/delete/copy/move so the tree can refresh. */
  onFilesChanged?: () => void;
}

const ROOT_KEY = "__root__";
const SKIPPED_DIRS = new Set(["node_modules", ".git", "target", "dist", ".next", ".venv", "__pycache__"]);

function FileTreePanel({
  projectPath,
  selectedPath,
  onSelect,
  refreshSignal = 0,
  changedPaths,
  onOpenHit,
  onOpenFolder,
  onAddContext,
  onFilesChanged,
}: FileTreePanelProps) {
  const { indexStatus, indexing, reindex } = useShell();
  const [dirs, setDirs] = useState<Record<string, FsEntry[]>>({});
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<IndexSearchHit[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [semantic, setSemantic] = useState(false);
  const [menu, setMenu] = useState<{ target: FileActionTarget | null; x: number; y: number } | null>(
    null,
  );

  const loadDir = useCallback(
    async (parentPath: string) => {
      if (!projectPath) return;
      try {
        const entries = await api.listDirectory(projectPath, parentPath === ROOT_KEY ? null : parentPath);
        setDirs((prev) => ({
          ...prev,
          [parentPath]: entries
            .filter((e) => !(e.isDir && SKIPPED_DIRS.has(e.name)))
            .sort((a, b) => (a.isDir === b.isDir ? a.name.localeCompare(b.name) : a.isDir ? -1 : 1)),
        }));
      } catch {
        setDirs((prev) => ({ ...prev, [parentPath]: [] }));
      }
    },
    [projectPath],
  );

  useEffect(() => {
    if (!projectPath) {
      setDirs({});
      setExpanded({});
      return;
    }
    setDirs({});
    setExpanded({});
    void loadDir(ROOT_KEY);
  }, [projectPath, loadDir]);

  useEffect(() => {
    if (!projectPath || refreshSignal === 0) return;
    const base = projectPath.replaceAll("\\", "/").replace(/\/$/, "");
    const dirsToReload = new Set<string>([ROOT_KEY]);
    if (changedPaths && changedPaths.length > 0) {
      for (const rel of changedPaths) {
        const norm = rel.replaceAll("\\", "/");
        const parts = norm.split("/").filter(Boolean);
        if (parts.length <= 1) {
          dirsToReload.add(ROOT_KEY);
          continue;
        }
        let acc = base;
        for (let i = 0; i < parts.length - 1; i++) {
          acc = `${acc}/${parts[i]}`;
          dirsToReload.add(acc);
        }
      }
    } else {
      for (const [path, isOpen] of Object.entries(expanded)) {
        if (isOpen && path !== ROOT_KEY) dirsToReload.add(path);
      }
    }
    for (const path of dirsToReload) {
      void loadDir(path);
    }
  }, [refreshSignal, changedPaths, projectPath, expanded, loadDir]);

  const runSearch = async () => {
    if (!projectPath || !query.trim()) return;
    setSearching(true);
    setSearchError("");
    try {
      const hits = semantic
        ? await api.indexSemanticSearch(projectPath, query.trim())
        : await api.indexSearch(projectPath, query.trim());
      setResults(hits);
    } catch (e) {
      setSearchError(e instanceof Error ? e.message : String(e));
      setResults(null);
    } finally {
      setSearching(false);
    }
  };

  const toggleDir = useCallback(
    (path: string) => {
      setExpanded((prev) => {
        const next = { ...prev, [path]: !prev[path] };
        if (next[path] && !dirs[path]) void loadDir(path);
        return next;
      });
    },
    [dirs, loadDir],
  );

  const relPath = (absPath: string) => {
    if (!projectPath) return absPath;
    const base = projectPath.replaceAll("\\", "/").replace(/\/?$/, "/");
    const norm = absPath.replaceAll("\\", "/");
    return norm.startsWith(base) ? norm.slice(base.length) : absPath;
  };

  const rebuildIndex = () => {
    reindex();
    if (query.trim()) void runSearch();
  };

  const refreshAfterChange = () => {
    if (onFilesChanged) {
      onFilesChanged();
      return;
    }
    void loadDir(ROOT_KEY);
    for (const [path, open] of Object.entries(expanded)) {
      if (open) void loadDir(path);
    }
  };

  const openMenu = (e: React.MouseEvent, target: FileActionTarget | null) => {
    e.preventDefault();
    e.stopPropagation();
    setMenu({ target, x: e.clientX, y: e.clientY });
  };

  const openHit = (hit: IndexSearchHit) => {
    if (!projectPath) return;
    const base = projectPath.replaceAll("\\", "/").replace(/\/?$/, "/");
    const abs = `${base}${hit.path}`;
    if (onOpenHit) onOpenHit(abs, hit.lineNumber);
    else onSelect(abs);
  };

  const renderEntries = (parentKey: string, depth: number) => {
    const entries = dirs[parentKey] ?? [];
    return entries.map((entry) => {
      const isOpen = Boolean(expanded[entry.path]);
      return (
        <div key={entry.path}>
          <div
            className={`editor-tree-row${entry.isDir ? " dir" : ""}${selectedPath === entry.path ? " selected" : ""}`}
            style={{ paddingLeft: 8 + depth * 14 }}
            onClick={() => (entry.isDir ? toggleDir(entry.path) : onSelect(entry.path))}
            onContextMenu={(e) =>
              openMenu(e, { path: entry.path, name: entry.name, isDir: entry.isDir })
            }
            title={`${entry.path} — right-click for file actions`}
          >
            <span className="editor-tree-caret">{entry.isDir ? (isOpen ? "▾" : "▸") : ""}</span>
            <span className="editor-tree-icon">{entry.isDir ? "📁" : "📄"}</span>
            <span className="editor-tree-name">{entry.name}</span>
          </div>
          {entry.isDir && isOpen && renderEntries(entry.path, depth + 1)}
        </div>
      );
    });
  };

  return (
    <div className="editor-tree-panel">
      <div className="editor-tree-header">Files</div>
      {isTauriRuntime() && (
        <div className="editor-tree-search">
          <div className="editor-tree-search-row">
            <input
              className="editor-tree-search-input"
              value={query}
              placeholder="Search & open files…"
              onChange={(e) => {
                setQuery(e.target.value);
                if (!e.target.value) setResults(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") void runSearch();
              }}
              disabled={!projectPath || searching}
              aria-label="Search workspace"
            />
            <button
              type="button"
              className="editor-tree-search-btn"
              onClick={() => void runSearch()}
              disabled={!projectPath || searching || !query.trim()}
            >
              {searching ? "…" : "Go"}
            </button>
            <label className="editor-tree-semantic" title="Keyword semantic search">
              <input
                type="checkbox"
                checked={semantic}
                onChange={(e) => setSemantic(e.target.checked)}
              />
              <span>Sem</span>
            </label>
            <button
              type="button"
              className="editor-tree-search-btn"
              onClick={() => rebuildIndex()}
              disabled={!projectPath || indexing}
              title="Rebuild workspace search index"
            >
              {indexing ? "…" : "Index"}
            </button>
          </div>
          <div className="editor-tree-index-status">
            {indexStatus
              ? `${indexStatus.indexedFiles.toLocaleString()} files · ${indexStatus.totalChars.toLocaleString()} chars${indexStatus.lastBuilt ? ` · ${new Date(indexStatus.lastBuilt).toLocaleTimeString()}` : ""}`
              : "Index builds on first search — use Rebuild to refresh."}
          </div>
          {searchError && <div className="editor-tree-search-error">{searchError}</div>}
          {results !== null && (
            <div className="editor-tree-results">
              {results.length === 0 ? (
                <div className="editor-tree-loading">No matches.</div>
              ) : (
                results.map((h, i) => (
                  <button
                    key={`${h.path}:${h.lineNumber}:${i}`}
                    type="button"
                    className="editor-tree-result"
                    onClick={() => openHit(h)}
                    title={`Open ${h.path}:${h.lineNumber}`}
                  >
                    <span className="editor-tree-result-path">
                      {h.path}:{h.lineNumber}
                    </span>
                    <span className="editor-tree-result-line">{h.line}</span>
                  </button>
                ))
              )}
            </div>
          )}
        </div>
      )}
      {results !== null ? null : (
        <div
          className="editor-tree"
          onContextMenu={(e) => {
            if (!projectPath) return;
            openMenu(e, null);
          }}
        >
          {!projectPath ? (
            <div className="editor-tree-empty">
              <p>No folder opened</p>
              {onOpenFolder ? (
                <button type="button" className="editor-tree-open-folder" onClick={onOpenFolder}>
                  Open Folder…
                </button>
              ) : null}
            </div>
          ) : (dirs[ROOT_KEY]?.length ?? 0) === 0 ? (
            <div className="editor-tree-loading">Empty workspace</div>
          ) : (
            renderEntries(ROOT_KEY, 0)
          )}
        </div>
      )}
      {menu && projectPath ? (
        <FileContextMenu
          root={projectPath}
          target={menu.target}
          x={menu.x}
          y={menu.y}
          onClose={() => setMenu(null)}
          onChanged={refreshAfterChange}
          onOpen={onSelect}
          onAddContext={onAddContext}
        />
      ) : null}
    </div>
  );
}

export default FileTreePanel;