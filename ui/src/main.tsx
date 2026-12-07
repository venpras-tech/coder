import React from "react";
import ReactDOM from "react-dom/client";
import { HashRouter } from "react-router-dom";
import App from "./App";
import { AppProvider } from "./context/AppContext";
import ErrorBoundary from "./components/ErrorBoundary";
import { isTauriRuntime, tauriInvoke } from "./lib/ipc";
import { applyTheme } from "./lib/theme";
import {
  applyUiFont,
  applyUiFontSize,
  applyUiZoom,
  readUiFont,
  readUiFontSize,
  readZoom,
} from "./lib/appearance";
import "@fontsource-variable/inter/wght.css";
import "@fontsource-variable/plus-jakarta-sans/wght.css";
import "@fontsource-variable/jetbrains-mono/wght.css";
import "./styles/index.css";
import "./styles/agent-shell.css";

// Resolve the saved appearance before the first render so dark mode / font
// size / zoom don't flash while React mounts.
try {
  applyTheme(localStorage.getItem("theme") || "light");
} catch {
  void 0;
}
applyUiFont(readUiFont());
applyUiFontSize(readUiFontSize());
void applyUiZoom(readZoom());

const rootEl = document.getElementById("root");
if (rootEl) {
  ReactDOM.createRoot(rootEl).render(
    <React.StrictMode>
      <HashRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <ErrorBoundary>
          <AppProvider>
            <App />
          </AppProvider>
        </ErrorBoundary>
      </HashRouter>
    </React.StrictMode>,
  );
}

if (isTauriRuntime()) {
  void tauriInvoke<boolean>("smoke_active")
    .then((active) => {
      if (active) return tauriInvoke<void>("smoke_boot_ok");
    })
    .catch(() => {});
}
