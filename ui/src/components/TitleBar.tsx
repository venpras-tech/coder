import { getCurrentWindow } from "@tauri-apps/api/window";
import { useShell } from "../context/AppContext";
import "./TitleBar.css";

function TitleBar() {
  const { theme, setTheme } = useShell();
  const win = getCurrentWindow();

  const darkThemes = ["dark", "midnight", "ocean", "forest"];
  const effectiveDark = theme === "system"
    ? window.matchMedia("(prefers-color-scheme: dark)").matches
    : darkThemes.includes(theme);

  const handleMinimize = () => win.minimize();
  const handleMaximize = () => win.toggleMaximize();
  const handleClose = () => win.close();
  const handleToggleTheme = () => setTheme(effectiveDark ? "light" : "dark");

  return (
    <div className="titlebar" data-tauri-drag-region>
      <div className="titlebar-drag" data-tauri-drag-region />
      <div className="titlebar-brand" data-tauri-drag-region>
        <span className="titlebar-brand-name">Vencoder</span>
        <span className="titlebar-brand-subtitle">your personal AI assistant</span>
      </div>
      <div className="titlebar-actions">
        <button
          type="button"
          className="titlebar-btn titlebar-theme-toggle"
          onClick={handleToggleTheme}
          title={`Switch to ${effectiveDark ? "light" : "dark"} theme`}
        >
          {effectiveDark ? (
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="5" />
              <line x1="12" y1="1" x2="12" y2="3" />
              <line x1="12" y1="21" x2="12" y2="23" />
              <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
              <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
              <line x1="1" y1="12" x2="3" y2="12" />
              <line x1="21" y1="12" x2="23" y2="12" />
              <line x1="4.22" y1="19.78" x2="5.64" y2="18.36" />
              <line x1="18.36" y1="5.64" x2="19.78" y2="4.22" />
            </svg>
          ) : (
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
            </svg>
          )}
        </button>
        <button
          type="button"
          className="titlebar-btn"
          onClick={handleMinimize}
          title="Minimize"
          aria-label="Minimize"
        >
          <svg width="12" height="12" viewBox="0 0 12 12">
            <rect x="2" y="5.5" width="8" height="1" fill="currentColor" />
          </svg>
        </button>
        <button
          type="button"
          className="titlebar-btn"
          onClick={handleMaximize}
          title="Maximize"
          aria-label="Maximize"
        >
          <svg width="12" height="12" viewBox="0 0 12 12">
            <rect x="2" y="2" width="8" height="8" rx="1" fill="none" stroke="currentColor" strokeWidth="1.2" />
          </svg>
        </button>
        <button
          type="button"
          className="titlebar-btn titlebar-btn-close"
          onClick={handleClose}
          title="Close"
          aria-label="Close window"
        >
          <svg width="12" height="12" viewBox="0 0 12 12">
            <line x1="3" y1="3" x2="9" y2="9" stroke="currentColor" strokeWidth="1.3" />
            <line x1="9" y1="3" x2="3" y2="9" stroke="currentColor" strokeWidth="1.3" />
          </svg>
        </button>
      </div>
    </div>
  );
}

export default TitleBar;