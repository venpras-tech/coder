import { useCallback, useEffect, useState } from "react";
import {
  api,
  type DownloadedModelInfo,
  type EmbeddingModelStatus,
} from "../../lib/ipc";
import "./EmbeddingSettingsPanel.css";

/** Load a dedicated embedding GGUF for semantic search and RAG attachments. */
export default function EmbeddingSettingsPanel() {
  const [status, setStatus] = useState<EmbeddingModelStatus | null>(null);
  const [models, setModels] = useState<DownloadedModelInfo[]>([]);
  const [folder, setFolder] = useState("");
  const [folderModels, setFolderModels] = useState<DownloadedModelInfo[]>([]);
  const [path, setPath] = useState("");
  const [pooling, setPooling] = useState("auto");
  const [contextSize, setContextSize] = useState("2048");
  const [queryPrefix, setQueryPrefix] = useState("");
  const [documentPrefix, setDocumentPrefix] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [isError, setIsError] = useState(false);

  const refresh = useCallback(async () => {
    const [nextStatus, downloaded] = await Promise.all([
      api.embeddingModelStatus(),
      api.listDownloadedModels(),
    ]);
    setStatus(nextStatus);
    setModels(downloaded);
    setPath((current) => current || nextStatus.path || nextStatus.savedPath || "");
    setQueryPrefix(nextStatus.queryPrefix ?? "");
    setDocumentPrefix(nextStatus.documentPrefix ?? "");
  }, []);

  useEffect(() => {
    void refresh().catch((error: unknown) => {
      setIsError(true);
      setMessage(String(error));
    });
  }, [refresh]);

  const report = (text: string, error = false) => {
    setMessage(text);
    setIsError(error);
  };

  const browseFolder = async () => {
    setBusy(true);
    try {
      const picked = await api.pickEmbeddingFolder();
      if (!picked) return;
      const found = await api.listModelsInFolder(picked);
      setFolder(picked);
      setFolderModels(found);
      report(
        found.length
          ? `Found ${found.length} model${found.length === 1 ? "" : "s"} in ${picked}.`
          : `No GGUF models found in ${picked}.`,
        found.length === 0,
      );
    } catch (error) {
      report(`Could not read models folder: ${String(error)}`, true);
    } finally {
      setBusy(false);
    }
  };

  const load = async () => {
    if (!path.trim()) {
      report("Choose a GGUF file first.", true);
      return;
    }
    setBusy(true);
    try {
      const next = await api.embeddingModelLoad(
        path.trim(),
        Number(contextSize) || 2048,
        pooling,
        queryPrefix,
        documentPrefix,
      );
      setStatus(next);
      report(
        `Loaded ${next.modelName ?? path.trim()} (${next.dimension ?? "?"}d, pooling ${next.pooling ?? "auto"}).`,
      );
    } catch (error) {
      report(`Load failed: ${String(error)}`, true);
    } finally {
      setBusy(false);
    }
  };

  const unload = async () => {
    setBusy(true);
    try {
      await api.embeddingModelUnload();
      await refresh();
      report("Embedding model unloaded. Semantic search is using keyword fallback.");
    } catch (error) {
      report(`Unload failed: ${String(error)}`, true);
    } finally {
      setBusy(false);
    }
  };

  const test = async () => {
    setBusy(true);
    try {
      const vectors = await api.embedTexts(
        ["How is authentication implemented?"],
        true,
      );
      const first = vectors[0] ?? [];
      report(
        `Embedding OK: ${vectors.length} vector(s), ${first.length} dimensions, first values [${first.slice(0, 4).map((v) => v.toFixed(3)).join(", ")}].`,
      );
    } catch (error) {
      report(`Embedding failed: ${String(error)}`, true);
    } finally {
      setBusy(false);
    }
  };

  const embedCandidates = models.filter((model) =>
    /embed|bge|e5|gte|minilm/i.test(model.fileName),
  );
  const suggestions = embedCandidates.length ? embedCandidates : models;
  const availableModels = folderModels.length ? folderModels : suggestions;
  const selectedModelPath = availableModels.some((model) => model.path === path) ? path : "";

  const formatSize = (bytes: number) => {
    if (!bytes) return "";
    const mb = bytes / (1024 * 1024);
    return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`;
  };

  return (
    <div className="settings-panel embed-panel">
      <h3 className="settings-panel-heading">Embedding model</h3>
      <p className="settings-hint">
        Load a small embedding GGUF to upgrade codebase semantic search and
        attached-file search from the built-in keyword fallback to neural
        vectors. Any embedding model with a compatible GGUF metadata header
        works; query/document prefixes below are opt-in. This is separate from
        the chat model and can stay loaded alongside it.
      </p>

      <div className={`embed-status${status?.loaded ? " is-loaded" : ""}`}>
        <span className="embed-status-dot" />
        <span>
          {status?.loaded
            ? `Loaded: ${status.modelName ?? status.path ?? "unknown"}`
            : "No embedding model loaded — keyword fallback active"}
        </span>
      </div>
      {status?.loaded && (
        <div className="embed-status-detail">
          {status.dimension ? `${status.dimension} dimensions` : ""}
          {status.contextSize ? ` · ${status.contextSize} token context` : ""}
          {status.pooling ? ` · pooling: ${status.pooling}` : ""}
          {status.queryPrefix ? " · query prefix set" : ""}
          {status.documentPrefix ? " · document prefix set" : ""}
        </div>
      )}

      <div className="settings-field">
        <label htmlFor="embed-model-path">GGUF file path</label>
        <div className="settings-input-row">
          <input
            id="embed-model-path"
            className="settings-input"
            list="embed-model-options"
            value={path}
            placeholder="models/embedding-model.gguf"
            onChange={(event) => setPath(event.target.value)}
          />
          <datalist id="embed-model-options">
            {suggestions.map((model) => (
              <option key={`${model.repoId}/${model.fileName}`} value={model.path} />
            ))}
          </datalist>
          <button
            type="button"
            className="settings-btn"
            disabled={busy}
            onClick={() => void browseFolder()}
            title="Choose a folder containing embedding GGUF models"
          >
            Browse…
          </button>
        </div>
        <p className="settings-hint">
          Type a path, or use Browse… to choose a folder and pick one of the models
          found in it. Absolute paths are used as-is; relative paths resolve inside
          the models folder. The path is remembered in settings.
        </p>
      </div>

      <div className="settings-field">
        <label htmlFor="embed-model-select">
          Available models{folder ? ` in ${folder}` : ""}
        </label>
        <select
          id="embed-model-select"
          className="settings-input"
          value={selectedModelPath}
          onChange={(event) => {
            const next = event.target.value;
            if (!next) return;
            setPath(next);
            const chosen = availableModels.find((model) => model.path === next);
            report(`Selected ${chosen?.fileName ?? next}. Click Load to activate it.`);
          }}
        >
          <option value="">Choose a model…</option>
          {availableModels.map((model) => (
            <option key={model.path} value={model.path}>
              {model.fileName}
              {formatSize(model.sizeBytes) ? ` · ${formatSize(model.sizeBytes)}` : ""}
            </option>
          ))}
        </select>
        {availableModels.length === 0 && (
          <p className="settings-hint">
            No GGUF models found. Use Browse… to pick a folder containing embedding models.
          </p>
        )}
      </div>

      <div className="settings-field embed-options">
        <div>
          <label htmlFor="embed-pooling">Pooling</label>
          <select
            id="embed-pooling"
            className="settings-input"
            value={pooling}
            onChange={(event) => setPooling(event.target.value)}
          >
            <option value="auto">auto (from GGUF)</option>
            <option value="last">last</option>
            <option value="mean">mean</option>
            <option value="cls">cls</option>
            <option value="rank">rank</option>
          </select>
        </div>
        <div>
          <label htmlFor="embed-context">Context tokens</label>
          <input
            id="embed-context"
            className="settings-input settings-input-num"
            type="number"
            min={64}
            max={32768}
            value={contextSize}
            onChange={(event) => setContextSize(event.target.value)}
          />
        </div>
      </div>

      <div className="settings-field embed-options">
        <div>
          <label htmlFor="embed-query-prefix">Query prefix</label>
          <input
            id="embed-query-prefix"
            className="settings-input"
            placeholder="none"
            value={queryPrefix}
            onChange={(event) => setQueryPrefix(event.target.value)}
          />
        </div>
        <div>
          <label htmlFor="embed-document-prefix">Document prefix</label>
          <input
            id="embed-document-prefix"
            className="settings-input"
            placeholder="none"
            value={documentPrefix}
            onChange={(event) => setDocumentPrefix(event.target.value)}
          />
        </div>
        <p className="settings-hint">
          Optional, model-specific retrieval instructions. Leave blank unless the
          embedding model's documentation requests them — the app never invents
          an instruction for an arbitrary model.
        </p>
      </div>

      <div className="settings-actions">
        <button
          type="button"
          className="settings-btn settings-btn-primary"
          disabled={busy}
          onClick={() => void load()}
        >
          {busy ? "Working…" : "Load"}
        </button>
        <button
          type="button"
          className="settings-btn"
          disabled={busy || !status?.loaded}
          onClick={() => void unload()}
        >
          Unload
        </button>
        <button
          type="button"
          className="settings-btn"
          disabled={busy || !status?.loaded}
          onClick={() => void test()}
        >
          Test embedding
        </button>
        <button
          type="button"
          className="settings-btn"
          disabled={busy}
          onClick={() => void refresh().catch((error: unknown) => report(String(error), true))}
        >
          Refresh
        </button>
      </div>

      {message && (
        <p className={`settings-hint${isError ? " embed-error" : ""}`}>{message}</p>
      )}
    </div>
  );
}
