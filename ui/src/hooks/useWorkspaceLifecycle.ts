import { useEffect } from "react";
import { api, isTauriRuntime, type IndexStatus } from "../lib/ipc";
import { activateWorkspace, deactivateWorkspace } from "../lib/workspaceLifecycle";

export interface WorkspaceLifecycleOptions {
  projectPath: string;
  systemPrompt: string;
  onIndexing: (indexing: boolean) => void;
  onIndexStatus: (status: IndexStatus) => void;
  onError?: (message: string, error: unknown) => void;
}

export function useWorkspaceLifecycle(opts: WorkspaceLifecycleOptions): void {
  const { projectPath, systemPrompt, onIndexing, onIndexStatus, onError } = opts;

  useEffect(() => {
    if (!isTauriRuntime()) return;
    if (!projectPath) {
      void deactivateWorkspace({
        setWorkspace: api.agentSetWorkspace,
        startWatcher: api.startFileWatcher,
        stopWatcher: api.stopFileWatcher,
        rebuildIndex: api.indexRebuild,
        onError,
      });
      return;
    }
    void activateWorkspace(projectPath, {
      setWorkspace: api.agentSetWorkspace,
      startWatcher: api.startFileWatcher,
      stopWatcher: api.stopFileWatcher,
      rebuildIndex: api.indexRebuild,
      onIndexing,
      onIndexStatus,
      onError,
    });
  }, [projectPath, onIndexing, onIndexStatus, onError]);

  useEffect(() => {
    if (!isTauriRuntime() || !projectPath) return;
    api.contextSetSystemPrompt(systemPrompt).catch((error) => {
      onError?.("Failed to set the system prompt", error);
    });
  }, [projectPath, systemPrompt, onError]);
}
