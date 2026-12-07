import { useEffect } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import TitleBar from "./TitleBar";
import DownloadBar from "./DownloadBar";
import Sidebar from "./Sidebar";
import BottomBar from "./BottomBar";
import HistoryPanel from "./HistoryPanel";
import StatusBanners from "./StatusBanners";
import IndexStatusChip from "./IndexStatusChip";
import GlobalShortcuts from "./GlobalShortcuts";
import CommandPalette from "./CommandPalette";
import NeedsModelDialog from "./NeedsModelDialog";
import { useModel } from "../context/AppContext";
import { AgentStreamProvider } from "../context/AgentStreamContext";
import type { OpenEditorTarget } from "../lib/ipc";
import { isChatRoute } from "../lib/chatRoute";
import "../styles/layout.css";

function Layout({ children }: { children: React.ReactNode }) {
  const location = useLocation();
  const navigate = useNavigate();
  const { modelPromptVisible, dismissModelPrompt, modelRestoreError, lastModel } = useModel();
  const showChatBar = isChatRoute(location.pathname);

  useEffect(() => {
    const onOpenInEditor = (e: Event) => {
      const detail = (e as CustomEvent<OpenEditorTarget | null>).detail;
      if (!detail) return;
      const path = typeof detail === "string" ? detail : detail.path;
      if (!path) return;
      const line = typeof detail === "string" ? undefined : detail.line;
      // Workspace already listens for this event and opens the file in a tab.
      // From other routes, hand the target over through the query string.
      if (location.pathname === "/workspace" || location.pathname === "/editor") return;
      const params = new URLSearchParams({ path });
      if (line != null) params.set("line", String(line));
      navigate(`/workspace?${params.toString()}`);
    };
    window.addEventListener("vencoder-open-editor", onOpenInEditor);
    return () => window.removeEventListener("vencoder-open-editor", onOpenInEditor);
  }, [navigate, location.pathname]);

  return (
    <div className="app">
      <GlobalShortcuts />
      <CommandPalette />
      <TitleBar />
      <DownloadBar />
      <a href="#page-main" className="skip-link">
        Skip to main content
      </a>
      <header className="app-top-status" aria-label="Connection status">
        <StatusBanners />
        <IndexStatusChip />
      </header>
      <div className="app-body">
        <Sidebar />
        <HistoryPanel />
        <main id="page-main" className="main" tabIndex={-1}>
          <AgentStreamProvider>
            <div className="page-content">{children}</div>
            {showChatBar ? <BottomBar /> : null}
          </AgentStreamProvider>
        </main>
      </div>
      <NeedsModelDialog
        open={modelPromptVisible}
        error={modelRestoreError}
        modelLabel={lastModel?.name}
        onProceed={() => {
          dismissModelPrompt();
          navigate("/agents");
        }}
        onDismiss={dismissModelPrompt}
      />
    </div>
  );
}

export default Layout;