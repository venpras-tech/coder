import { useRef, useEffect, useLayoutEffect, useCallback, useMemo, useState } from "react";
import { createPortal } from "react-dom";
import { useNavigate, useLocation } from "react-router-dom";
import { listen } from "@tauri-apps/api/event";
import { useChat, useAgentSettings, useShell, useContextPane, useModel } from "../context/AppContext";
import ContextSelector from "./ContextSelector";
import AttachmentsPanel from "./AttachmentsPanel";
import ComposerAttachments from "./ComposerAttachments";
import {
  MAX_COMPOSER_ATTACHMENTS,
  attachmentOnlyPrompt,
  mergeAttachments,
  readComposerAttachment,
  withAttachmentPlaceholders,
  type ComposerAttachment,
} from "../lib/composerAttachments";
import { api, type ContextUsage, type McpServerStatus, type WorkerInfo } from "../lib/ipc";
import { isAgentCapableLocalModel } from "../lib/agentPrepare";
import { parseWorkflowInvocation } from "../lib/workflowPrompt";
import {
  activeMention,
  filterMentionFiles,
  listWorkspaceFiles,
  MENTION_COMMANDS,
  parseMentionTarget,
  splitMentionRange,
} from "../lib/mention";
import { useComposerSend } from "../hooks/useComposerSend";
import { usePlanExecution } from "../hooks/usePlanExecution";
import { useMessageQueue } from "../hooks/useMessageQueue";
import { useAgentStreamContext } from "../context/AgentStreamContext";
import { trackAbort } from "../hooks/useAgentStream";
import { isChatRoute } from "../lib/chatRoute";
import "./BottomBar.css";

function ChatComposer() {
  const {
    composerDraft,
    setComposerDraft,
    currentMode,
    setMode,
    isProcessing,
    addActivity,
    addMessage,
    truncateMessages,
    messages,
    newChatSession,
  } = useChat();
  const { verify, yolo, setYolo, maxSteps, tokenBudget, decompose, settings } =
    useAgentSettings();

  const approvalMode = yolo ? "auto" : "ask";
  const changeApprovalMode = (mode: "ask" | "auto") => {
    if (mode === approvalMode) return;
    setYolo(mode === "auto");
    addActivity(
      `Tool approval: ${mode === "auto" ? "auto approve" : "ask for approval"}`,
      "status",
    );
  };
  const { hitlGate, projectPath } = useShell();
  const { clearContext, addContextPath, contextState, setContextState } = useContextPane();
  const { modelMeta, modelName, modelProvider } = useModel();

  const navigate = useNavigate();
  const location = useLocation();
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const inputHistIdxRef = useRef<number | null>(null);
  const [runInBackground, setRunInBackground] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [customMode, setCustomMode] = useState<string>("");
  const [activeWorkflow, setActiveWorkflow] = useState<string>("");
  const [, setModes] = useState<Array<{ name: string; description: string }>>([]);
  const [workflows, setWorkflows] = useState<Array<{ name: string; description: string }>>([]);
  const [workers, setWorkers] = useState<WorkerInfo[]>([]);

  // Cursor/OpenCode-style chat attachments: pasted files, images and
  // screenshots live here until the turn is sent (or the chip is removed).
  const [attachments, setAttachments] = useState<ComposerAttachment[]>([]);
  const [attachmentError, setAttachmentError] = useState<string | null>(null);
  const [isDropping, setIsDropping] = useState(false);

  // Live context-window usage shown next to the input, refreshed after every
  // prepared turn so the meter reflects the pinned buffers plus history.
  const [contextUsage, setContextUsage] = useState<ContextUsage | null>(null);
  const [mcpStatuses, setMcpStatuses] = useState<Record<string, McpServerStatus>>({});
  const { indexStale, dismissIndexStale } = useAgentStreamContext();
  // `@` typeahead state: the active token under the caret and its candidates.
  const [mention, setMention] = useState<{ query: string; start: number } | null>(null);
  const [mentionFiles, setMentionFiles] = useState<string[]>([]);
  const [mentionActive, setMentionActive] = useState(0);
  // The menu is portalled to <body> so the composer pill's `overflow: hidden`
  // and the chat surface's stacking context cannot clip it.
  const [mentionMenuStyle, setMentionMenuStyle] = useState<React.CSSProperties | null>(null);
  const [viewportVersion, setViewportVersion] = useState(0);

  const refreshContextUsage = useCallback(() => {
    void api
      .contextStatus()
      .then(setContextUsage)
      .catch(() => undefined);
  }, []);
  useEffect(() => {
    refreshContextUsage();
    void api
      .mcpStatus()
      .then(setMcpStatuses)
      .catch(() => undefined);
  }, [refreshContextUsage]);

  const mcpToolCount = Object.values(mcpStatuses).reduce(
    (sum, status) => sum + (status.ok ? status.toolCount : 0),
    0,
  );

  const contextSegments = useMemo(() => {
    const limit = Math.max(1, contextUsage?.limit ?? 1);
    const palette = ["#0ea5e9", "#8b5cf6", "#f59e0b", "#10b981", "#ef4444"];
    return Object.entries(contextUsage?.breakdown ?? {})
      .filter(([, tokens]) => tokens > 0)
      .slice(0, palette.length)
      .map(([name, tokens], i) => ({
        name,
        width: Math.min(100, (tokens / limit) * 100),
        color: palette[i % palette.length],
      }));
  }, [contextUsage]);

  const rebuildStaleIndex = useCallback(() => {
    if (!projectPath) return;
    void api
      .indexRebuild(projectPath)
      .then(() => {
        dismissIndexStale();
        refreshContextUsage();
        addActivity("Workspace index rebuilt", "index");
      })
      .catch((err) =>
        addActivity(`Index rebuild failed: ${err instanceof Error ? err.message : String(err)}`, "error"),
      );
  }, [addActivity, dismissIndexStale, projectPath, refreshContextUsage]);

  const clearAttachments = useCallback(() => {
    setAttachments([]);
    setAttachmentError(null);
  }, []);

  const removeAttachment = useCallback((id: string) => {
    setAttachments((prev) => prev.filter((a) => a.id !== id));
    setAttachmentError(null);
  }, []);

  /** Read past clipboard/drop files into compact chips. Text is inlined at
   *  send time; images stay as data URLs; native paths also feed RAG. */
  const addFiles = useCallback(
    async (files: File[]) => {
      if (files.length === 0) return;
      const settled = await Promise.allSettled(files.map((file) => readComposerAttachment(file)));
      const read = settled.flatMap((result) =>
        result.status === "fulfilled" ? [result.value] : [],
      );
      const errors = settled.flatMap((result) =>
        result.status === "rejected"
          ? [result.reason instanceof Error ? result.reason.message : String(result.reason)]
          : [],
      );

      if (read.length > 0) {
        const next = mergeAttachments(attachments, read);
        const added = next.length - attachments.length;
        if (added > 0) setAttachments(next);
        if (added > 0) {
          addActivity(`Attached ${added} ${added === 1 ? "item" : "items"} to this message.`, "status");
        }
        if (added < read.length) {
          errors.push(`Only ${MAX_COMPOSER_ATTACHMENTS} attachments are supported per message.`);
        }
        if (added === read.length) setAttachmentError(null);
      }
      if (errors.length > 0) {
        const message = errors.join(" ");
        setAttachmentError(message);
        addActivity(message, "error");
      }
    },
    [addActivity, attachments],
  );

  const handlePaste = useCallback(
    (event: React.ClipboardEvent<HTMLTextAreaElement>) => {
      const items = Array.from(event.clipboardData?.items ?? []);
      const files = items
        .filter((item) => item.kind === "file")
        .map((item) => item.getAsFile())
        .filter((file): file is File => Boolean(file));
      if (files.length === 0) return;
      // Let ordinary text pastes keep their native behaviour.
      event.preventDefault();
      void addFiles(files);
    },
    [addFiles],
  );

  const dragHasFiles = (transfer: DataTransfer) =>
    Array.from(transfer.types ?? []).includes("Files") || transfer.files.length > 0;

  const handleDrop = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      if (!dragHasFiles(event.dataTransfer)) return;
      event.preventDefault();
      setIsDropping(false);
      void addFiles(Array.from(event.dataTransfer.files));
    },
    [addFiles],
  );

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    if (!dragHasFiles(event.dataTransfer)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    setIsDropping(true);
  };

  const handleDragLeave = (event: React.DragEvent<HTMLDivElement>) => {
    const next = event.relatedTarget as Node | null;
    if (!next || !event.currentTarget.contains(next)) setIsDropping(false);
  };

  // Pause state belongs to the current run: a new turn always starts unpaused,
  // and backend events keep external pause/resume (e.g. loopback API) in sync.
  useEffect(() => {
    if (!isProcessing) setIsPaused(false);
  }, [isProcessing]);

  useEffect(() => {
    const paused = listen<{ sessionId: number }>("agent://paused", () => setIsPaused(true));
    const resumed = listen<{ sessionId: number }>("agent://resumed", () => setIsPaused(false));
    return () => {
      void paused.then((fn) => fn());
      void resumed.then((fn) => fn());
    };
  }, []);

  // Load a flat workspace file index once per project for the `@` typeahead.
  useEffect(() => {
    if (!projectPath) {
      setMentionFiles([]);
      return;
    }
    let cancelled = false;
    void listWorkspaceFiles(projectPath).then((files) => {
      if (!cancelled) setMentionFiles(files);
    });
    return () => {
      cancelled = true;
    };
  }, [projectPath]);

  // Candidates for the current mention token: static commands first, then files.
  const mentionCandidates = useMemo(() => {
    if (!mention) return [] as Array<{ kind: "cmd" | "file"; value: string; hint?: string }>;
    const { pathQuery, range } = splitMentionRange(mention.query.replace(/^@/, ""));
    const cmds = MENTION_COMMANDS.filter((c) => c.token.slice(1).startsWith(pathQuery)).map((c) => ({
      kind: "cmd" as const,
      value: c.token,
      hint: c.hint,
    }));
    const files = filterMentionFiles(mentionFiles, pathQuery).map((f) => ({
      kind: "file" as const,
      value: `@${f}${range}`,
      hint: range ? `Attach ${range.replace("#", "lines ")}` : undefined,
    }));
    return [...cmds, ...files].slice(0, 12);
  }, [mention, mentionFiles]);

  useEffect(() => {
    setMentionActive(0);
  }, [mention?.query]);

  const showMentionMenu = mention !== null && mentionCandidates.length > 0;

  useEffect(() => {
    const refresh = () => setViewportVersion((v) => v + 1);
    window.addEventListener("resize", refresh);
    // Capture scrolls in the chat pane as well as the window.
    window.addEventListener("scroll", refresh, true);
    return () => {
      window.removeEventListener("resize", refresh);
      window.removeEventListener("scroll", refresh, true);
    };
  }, []);

  // Anchor the portalled menu just above the textarea. This runs after layout
  // so auto-resize of the textarea is included in the measurement.
  useLayoutEffect(() => {
    if (!showMentionMenu) {
      setMentionMenuStyle(null);
      return;
    }
    const el = textareaRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const margin = 12;
    const gap = 8;
    const width = Math.min(Math.max(rect.width, 300), window.innerWidth - margin * 2);
    const left = Math.min(Math.max(rect.left, margin), window.innerWidth - width - margin);
    const maxHeight = Math.min(260, Math.max(120, rect.top - gap - margin));
    const top = Math.max(margin, rect.top - gap - maxHeight);
    setMentionMenuStyle({ top, left, width, maxHeight });
  }, [showMentionMenu, composerDraft, mentionCandidates.length, viewportVersion]);

  // Load user-authored modes/workflows/workers so the composer can offer them.
  // Backend CRUD emits change events; refresh both here and in the manager so a
  // newly created recipe is selectable without restarting the app.
  const refreshRecipes = useCallback(() => {
    void api.modesLoad().then((list) => setModes(list ?? [])).catch(() => {});
    void api.workflowsLoad().then((list) => setWorkflows(list ?? [])).catch(() => {});
    void api.workersLoad().then((list) => setWorkers(list ?? [])).catch(() => {});
  }, []);

  useEffect(() => {
    refreshRecipes();
    let disposed = false;
    const eventNames = [
      "agent://workflows-changed",
      "agent://workers-changed",
      "agent://modes-changed",
    ];
    const listeners = eventNames.map((event) =>
      listen(event, () => {
        if (!disposed) refreshRecipes();
      }),
    );
    const onLocalRefresh = () => refreshRecipes();
    window.addEventListener("vencoder-recipes-refresh", onLocalRefresh);
    return () => {
      disposed = true;
      window.removeEventListener("vencoder-recipes-refresh", onLocalRefresh);
      for (const listener of listeners) void listener.then((unlisten) => unlisten());
    };
  }, [refreshRecipes]);

  const resetInputHistory = useCallback(() => {
    inputHistIdxRef.current = null;
  }, []);

  const { pendingPlan, setPendingPlan, discardPlan, executePlan } = usePlanExecution({
    refreshContextUsage,
  });

  const { sendPrompt } = useComposerSend({
    navigate,
    location,
    setComposerDraft,
    resetInputHistory,
    setPendingPlan,
    discardPlan,
    refreshContextUsage,
    settings,
    maxSteps,
    verify,
    tokenBudget,
    decompose,
    runInBackground,
    customMode,
    activeWorkflow,
  });

  const { queue, steeringId, enqueueMessage, steerQueued, dequeueMessage, moveQueued, editQueued } =
    useMessageQueue({
    isProcessing,
    sendPrompt,
    onEnqueue: () => {
      setComposerDraft("");
      inputHistIdxRef.current = null;
    },
    onQueueUserTurn: (text, turnId) => {
      addMessage({ role: "user", content: text, turnId });
    },
    addActivity,
  });

  const [editingQueueId, setEditingQueueId] = useState<string | null>(null);
  const [queueDraft, setQueueDraft] = useState("");

  const { trimToast, dismissTrimToast, verifyToast, dismissVerifyToast } = useAgentStreamContext();

  const userInputHistory = useMemo(
    () =>
      messages.filter((m) => m.role === "user" && (m.content || "").trim()).map((m) => m.content),
    [messages],
  );

  const placeholders = useMemo(
    () => ({
      auto: "Auto picks Ask vs Agent from your message",
      agent: "Plan, build, / for skills, @ for context",
      ask: "Ask a question, @ for context",
      plan: "Describe what you want planned…",
    }),
    [],
  );

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = Math.min(textareaRef.current.scrollHeight, 140) + "px";
    }
  }, [composerDraft]);

  useEffect(() => {
    const onPrefill = (e: Event) => {
      const detail = (e as CustomEvent).detail;
      const text = typeof detail === "string" ? detail : "";
      if (text) {
        setComposerDraft(text);
        requestAnimationFrame(() => {
          textareaRef.current?.focus();
          textareaRef.current?.setSelectionRange(text.length, text.length);
        });
      }
    };
    window.addEventListener("vencoder-prefill-composer", onPrefill);
    return () => window.removeEventListener("vencoder-prefill-composer", onPrefill);
  }, [setComposerDraft]);

  // Append text sent from elsewhere (e.g. a terminal selection via @mention)
  // without clobbering an in-progress draft.
  useEffect(() => {
    const onInsert = (e: Event) => {
      const detail = (e as CustomEvent).detail;
      const text = typeof detail === "string" ? detail : "";
      if (!text) return;
      const joined = composerDraft ? `${composerDraft.replace(/\s+$/, "")}\n${text}` : text;
      setComposerDraft(joined);
      requestAnimationFrame(() => {
        textareaRef.current?.focus();
        textareaRef.current?.setSelectionRange(joined.length, joined.length);
      });
    };
    window.addEventListener("vencoder-insert-composer", onInsert);
    return () => window.removeEventListener("vencoder-insert-composer", onInsert);
  }, [composerDraft, setComposerDraft]);

  useEffect(() => {
    if (!isChatRoute(location.pathname)) return;
    const p = sessionStorage.getItem("homePrompt");
    if (!p) return;
    sessionStorage.removeItem("homePrompt");
    setComposerDraft(p);
    requestAnimationFrame(() => {
      textareaRef.current?.focus();
      textareaRef.current?.setSelectionRange(p.length, p.length);
    });
  }, [location.pathname, setComposerDraft]);

  useEffect(() => {
    const onFocusComposer = () => {
      requestAnimationFrame(() => {
        const el = textareaRef.current;
        if (el) {
          el.focus();
          const len = el.value.length;
          el.setSelectionRange(len, len);
        }
      });
    };
    window.addEventListener("vencoder-focus-composer", onFocusComposer);
    return () => window.removeEventListener("vencoder-focus-composer", onFocusComposer);
  }, []);

  useEffect(() => {
    const onSendPrompt = (e: Event) => {
      const detail = (e as CustomEvent).detail;
      const text = typeof detail === "string" ? detail : "";
      if (text) void sendPrompt(text);
    };
    window.addEventListener("vencoder-send-prompt", onSendPrompt);
    return () => window.removeEventListener("vencoder-send-prompt", onSendPrompt);
  }, [sendPrompt]);

  useEffect(() => {
    const onEditRequest = (e: Event) => {
      const detail = (e as CustomEvent<{ index?: number; text?: string }>).detail;
      if (typeof detail?.text !== "string") return;
      if (typeof detail.index === "number") truncateMessages(detail.index);
      setComposerDraft(detail.text);
      requestAnimationFrame(() => {
        textareaRef.current?.focus();
        textareaRef.current?.setSelectionRange(detail.text!.length, detail.text!.length);
      });
    };
    window.addEventListener("vencoder-edit-request", onEditRequest);
    return () => window.removeEventListener("vencoder-edit-request", onEditRequest);
  }, [setComposerDraft, truncateMessages]);

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const text = composerDraft.trim();
    const hasAttachments = attachments.length > 0;
    if (!text && !hasAttachments) return;

    if (text.startsWith("/")) {
      const invocation = parseWorkflowInvocation(
        text,
        workflows.map((w) => w.name),
      );
      if (invocation) {
        setActiveWorkflow(invocation.name);
        if (!invocation.goal) {
          addActivity(
            `Workflow /${invocation.name} selected — add a goal after the command.`,
            "status",
          );
          setComposerDraft("");
          return;
        }
        const goal = withAttachmentPlaceholders(invocation.goal, attachments);
        const accepted = await sendPrompt(goal, {
          workflow: invocation.name,
          attachments,
        });
        if (accepted) clearAttachments();
        return;
      }
      handleSlashCommand(text);
      setComposerDraft("");
      return;
    }

    // The prompt carries compact placeholders so the model sees the same
    // attachment names as the chips in the composer.
    const promptText = withAttachmentPlaceholders(
      text || attachmentOnlyPrompt(attachments),
      attachments,
    );

    // While a run is in flight, submitting queues instead of starting a second
    // concurrent run. The queue entry can then be steered into the live run, or
    // left to send when the run finishes.
    if (isProcessing) {
      enqueueMessage(promptText, attachments);
      clearAttachments();
      return;
    }

    const accepted = await sendPrompt(promptText, { attachments });
    if (accepted) clearAttachments();
  };

  const handleCancel = () => {
    setIsPaused(false);
    trackAbort(api.abortAgentExecution().catch(() => {}));
  };

  const handlePause = () => {
    trackAbort(
      api
        .pauseAgentExecution()
        .then(() => {
          // The stage/activity update comes from agent://paused so loopback-API
          // pauses look identical to button pauses.
          setIsPaused(true);
        })
        .catch((err) => {
          addActivity(`Could not pause: ${err instanceof Error ? err.message : String(err)}`, "error");
        }),
    );
  };

  const handleResume = () => {
    trackAbort(
      api
        .resumeAgentExecution()
        .then(() => {
          // The stage/activity update comes from agent://resumed.
          setIsPaused(false);
        })
        .catch((err) => {
          addActivity(`Could not resume: ${err instanceof Error ? err.message : String(err)}`, "error");
        }),
    );
  };

  const handleSlashCommand = (cmd: string) => {
    const c = cmd.toLowerCase();
    if (c === "/new" || c === "/n") {
      newChatSession();
      navigate("/");
      return;
    }
    if (c === "/agents" || c === "/models" || c === "/m") {
      navigate("/models");
      return;
    }
    if (c === "/index" || c === "/i") {
      navigate("/workspace");
      return;
    }
    if (c === "/automation" || c === "/automations") {
      navigate("/settings#automations");
      return;
    }
    if (c === "/clear") {
      clearContext();
      return;
    }
    if (c === "/undo" || c === "/rewind") {
      window.dispatchEvent(new CustomEvent("vencoder-undo-turn"));
      return;
    }
    const modeMatch = cmd.match(/^\/mode\s+(agent|ask|plan)$/i);
    if (modeMatch) {
      setMode(modeMatch[1].toLowerCase());
      return;
    }
    const workflowMatch = cmd.match(/^\/workflow\s+(\S+)$/i);
    if (workflowMatch) {
      const name = workflowMatch[1];
      if (name.toLowerCase() === "none" || name === "-") {
        setActiveWorkflow("");
        addActivity("Workflow cleared", "status");
      } else if (workflows.some((w) => w.name === name)) {
        setActiveWorkflow(name);
        addActivity(`Workflow: ${name}`, "status");
      } else {
        addActivity(`Unknown workflow: ${name}`, "error");
      }
    }
  };

  const openContextSelector = () => {
    window.dispatchEvent(new CustomEvent("vencoder-open-context-selector"));
  };

  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const cancelRecordingRef = useRef(false);
  // Push-to-talk: set while the mic button is held so a release that races the
  // async `getUserMedia` handshake still ends the clip instead of hanging.
  const pttHeldRef = useRef(false);

  const startDictation = async () => {
    if (recording || transcribing) return;
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      addActivity(
        `Microphone unavailable — ${err instanceof Error ? err.message : "check permissions"}`,
        "error",
      );
      return;
    }
    const chunks: Blob[] = [];
    const recorder = new MediaRecorder(stream);
    recorderRef.current = recorder;
    cancelRecordingRef.current = false;
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data);
    };
    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      recorderRef.current = null;
      setRecording(false);
      if (cancelRecordingRef.current) {
        addActivity("Dictation cancelled", "status");
        return;
      }
      setTranscribing(true);
      const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
      blob
        .arrayBuffer()
        .then((buf) => api.voiceTranscribeData(Array.from(new Uint8Array(buf)), "webm"))
        .then((text) => {
          const t = text.trim();
          if (!t) return;
          setComposerDraft((cur) => (cur ? `${cur} ${t}` : t));
        })
        .catch((err) =>
          addActivity(
            `Transcription failed — ${err instanceof Error ? err.message : String(err)}`,
            "error",
          ),
        )
        .finally(() => setTranscribing(false));
    };
    recorder.start();
    setRecording(true);
    // The pointer was released while we waited for the mic — close the clip now.
    if (!pttHeldRef.current) stopDictation();
  };

  const stopDictation = () => {
    recorderRef.current?.stop();
  };

  const cancelDictation = () => {
    cancelRecordingRef.current = true;
    recorderRef.current?.stop();
  };

  // Escape cancels an in-flight recording without transcribing it.
  useEffect(() => {
    if (!recording) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        cancelRecordingRef.current = true;
        recorderRef.current?.stop();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [recording]);

  const acceptMention = (cand: { kind: "cmd" | "file"; value: string } | undefined) => {
    if (!cand || !mention) return;
    const before = composerDraft.slice(0, mention.start);
    const after = composerDraft.slice(mention.start + 1 + mention.query.length);
    // A file mention pins the path and leaves a trailing space; a static
    // command sends its token through as plain text for the model.
    const insert = cand.kind === "file" ? `${cand.value} ` : `${cand.value} `;
    const next = `${before}${insert}${after}`;
    if (cand.kind === "file") {
      const target = parseMentionTarget(cand.value);
      if (target.startLine != null) {
        const segment = {
          path: target.path,
          startLine: target.startLine,
          endLine: target.endLine,
        };
        setContextState({
          code: [
            ...contextState.code.filter(
              (s) => !(s.path === segment.path && s.startLine === segment.startLine),
            ),
            segment,
          ],
        });
      } else {
        addContextPath(target.path);
      }
    } else if (cand.value === "@web") {
      // Cursor-style explicit web context. This is optional: the model still
      // chooses web_search on its own when a request needs live information.
      setContextState({ browser: true });
      addActivity("Live web context attached.", "status");
    }
    setComposerDraft(next);
    setMention(null);
    requestAnimationFrame(() => {
      const caret = before.length + insert.length;
      textareaRef.current?.focus();
      textareaRef.current?.setSelectionRange(caret, caret);
    });
  };

  const handleDraftChange = (value: string, caret: number) => {
    inputHistIdxRef.current = null;
    setComposerDraft(value);
    setMention(activeMention(value, caret));
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // `@` typeahead navigation takes priority while the menu is open.
    if (mention && mentionCandidates.length > 0) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setMentionActive((i) => (i + 1) % mentionCandidates.length);
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        setMentionActive((i) => (i - 1 + mentionCandidates.length) % mentionCandidates.length);
        return;
      }
      if (e.key === "Enter" || e.key === "Tab") {
        e.preventDefault();
        acceptMention(mentionCandidates[mentionActive]);
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        setMention(null);
        return;
      }
    }
    if (e.key === "Tab" && e.shiftKey) {
      // Cycle permission modes, Claude Code style: Agent → Plan → Ask → Agent.
      e.preventDefault();
      const order = ["auto", "agent", "plan", "ask"];
      const i = order.indexOf(currentMode);
      setMode(order[(i + 1) % order.length] ?? "agent");
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      inputHistIdxRef.current = null;
      void handleSubmit();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
      e.preventDefault();
      const uh = userInputHistory;
      if (uh.length === 0) return;
      let idx = inputHistIdxRef.current;
      if (e.key === "ArrowUp") {
        if (idx === null) idx = uh.length;
        idx = Math.max(0, idx - 1);
      } else {
        if (idx === null) idx = -1;
        idx = Math.min(uh.length, idx + 1);
      }
      inputHistIdxRef.current = idx;
      if (idx >= 0 && idx < uh.length) {
        setComposerDraft(uh[idx]);
      } else {
        setComposerDraft("");
      }
    }
  };

  const showStatusRow = isProcessing;

    const smallModelAgent =
    (currentMode === "agent" || currentMode === "auto") &&
    modelMeta?.nParams != null &&
    modelMeta.nParams !== 0 &&
    !isAgentCapableLocalModel(modelMeta.nParams);

  const body = (
    <>
      {trimToast && (
        <div className="trim-toast" role="status">
          <span className="trim-toast-text">
            Context trimmed — dropped {trimToast.dropped}, kept {trimToast.remaining} turns
          </span>
          <button
            type="button"
            className="trim-toast-dismiss"
            onClick={dismissTrimToast}
            aria-label="Dismiss"
          >
            ✕
          </button>
        </div>
      )}
      {verifyToast && (
        <div className={`verify-toast ${verifyToast.ok ? "ok" : "error"}`} role="status">
          <span className="verify-toast-text">
            {verifyToast.ok ? "✓ Verify passed" : "⚠ Verify found issues"}
            {verifyToast.command ? ` · ${verifyToast.command}` : ""}
          </span>
          <button
            type="button"
            className="trim-toast-dismiss"
            onClick={dismissVerifyToast}
            aria-label="Dismiss"
          >
            ✕
          </button>
        </div>
      )}
      {showStatusRow ? (
        <div className="status-bar status-bar-top" role="status" aria-live="polite" aria-atomic="true">
          {isProcessing ? <span className="backend-status">Processing…</span> : <span className="backend-status" aria-hidden="true" />}
        </div>
      ) : null}
      <div className="input-row-wrap">
        <form className="input-wrap" onSubmit={(e) => void handleSubmit(e)} aria-busy={isProcessing}>
          <div
            className={`composer-pill ${isProcessing ? "processing" : ""}${isDropping ? " drop-target" : ""}`}
            onDragEnter={handleDragOver}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <div className="composer-pill-body">
              {isDropping && (
                <div className="composer-drop-overlay" aria-hidden="true">
                  Drop files or screenshots to attach
                </div>
              )}
              {showMentionMenu &&
                mentionMenuStyle &&
                typeof document !== "undefined" &&
                createPortal(
                  <ul
                    className="mention-menu"
                    role="listbox"
                    aria-label="Context suggestions"
                    style={mentionMenuStyle}
                  >
                    {mentionCandidates.map((c, i) => (
                      <li key={`${c.kind}-${c.value}`} role="option" aria-selected={i === mentionActive}>
                        <button
                          type="button"
                          className={`mention-item${i === mentionActive ? " active" : ""}`}
                          onMouseEnter={() => setMentionActive(i)}
                          onMouseDown={(e) => {
                            e.preventDefault();
                            acceptMention(c);
                          }}
                        >
                          <span className="mention-kind">{c.kind === "cmd" ? "⌘" : "📄"}</span>
                          <span className="mention-value">{c.value}</span>
                          {c.hint && <span className="mention-hint">{c.hint}</span>}
                        </button>
                      </li>
                    ))}
                  </ul>,
                  document.body,
                )}
              <ComposerAttachments
                attachments={attachments}
                error={attachmentError}
                onRemove={removeAttachment}
              />
              {attachments.some((a) => a.kind === "image") && modelProvider === "Local" && (
                <div className="composer-attachments-hint" role="status">
                  The local engine doesn’t read images — switch to a vision-capable provider to use them.
                </div>
              )}
              <div className="composer-pill-input-row">
                <button
                  type="button"
                  className="composer-plus-btn"
                  onClick={openContextSelector}
                  title="Attach or add context"
                  aria-label="Attach or add context"
                >
                  +
                </button>
                <textarea
                  className="composer-textarea"
                  ref={textareaRef}
                  value={composerDraft}
                  onChange={(e) => {
                    handleDraftChange(e.target.value, e.target.selectionStart ?? e.target.value.length);
                  }}
                  onKeyDown={handleKeyDown}
                  onPaste={handlePaste}
                  rows={1}
                  placeholder={
                    hitlGate
                      ? "Waiting for your approval…"
                      : isProcessing
                        ? "Send follow-up"
                        : attachments.length > 0 && !composerDraft.trim()
                          ? "Add a note, or just send the attachments"
                          : placeholders[currentMode as keyof typeof placeholders] || placeholders.agent
                  }
                  aria-label="Chat message"
                  disabled={Boolean(hitlGate)}
                />
              </div>
            </div>
            {queue.length > 0 && (
              <div className="steer-queue" role="group" aria-label="Queued messages">
                <div className="steer-queue-title">
                  Queued ({queue.length}) — steers the run in progress
                </div>
                <ul className="steer-queue-list">
                  {queue.map((m, qi) => (
                    <li key={m.id} className="steer-queue-item">
                      {editingQueueId === m.id ? (
                        <>
                          <input
                            className="steer-queue-edit"
                            value={queueDraft}
                            autoFocus
                            onChange={(e) => setQueueDraft(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                e.preventDefault();
                                editQueued(m.id, queueDraft);
                                setEditingQueueId(null);
                              } else if (e.key === "Escape") {
                                e.preventDefault();
                                setEditingQueueId(null);
                              }
                            }}
                          />
                          <span className="steer-queue-actions">
                            <button
                              type="button"
                              className="steer-queue-btn steer-queue-steer"
                              onClick={() => {
                                editQueued(m.id, queueDraft);
                                setEditingQueueId(null);
                              }}
                              title="Save changes"
                            >
                              Save
                            </button>
                          </span>
                        </>
                      ) : (
                        <>
                          <span className="steer-queue-text" title={m.text}>
                            {m.text}
                          </span>
                          <span className="steer-queue-actions">
                            <button
                              type="button"
                              className="steer-queue-btn"
                              onClick={() => moveQueued(m.id, -1)}
                              disabled={qi === 0}
                              title="Move earlier"
                              aria-label="Move queued message earlier"
                            >
                              ↑
                            </button>
                            <button
                              type="button"
                              className="steer-queue-btn"
                              onClick={() => moveQueued(m.id, 1)}
                              disabled={qi === queue.length - 1}
                              title="Move later"
                              aria-label="Move queued message later"
                            >
                              ↓
                            </button>
                            <button
                              type="button"
                              className="steer-queue-btn"
                              onClick={() => {
                                setEditingQueueId(m.id);
                                setQueueDraft(m.text);
                              }}
                              title="Edit this queued message"
                              aria-label="Edit queued message"
                            >
                              ✎
                            </button>
                            <button
                              type="button"
                              className="steer-queue-btn steer-queue-steer"
                              onClick={() => void steerQueued(m.id)}
                              disabled={steeringId === m.id}
                              title="Inject this message into the agent's current run"
                            >
                              {steeringId === m.id ? "Steering…" : "Steer"}
                            </button>
                            <button
                              type="button"
                              className="steer-queue-btn"
                              onClick={() => dequeueMessage(m.id)}
                              title="Remove from the queue"
                              aria-label={`Remove queued message: ${m.text.slice(0, 40)}`}
                            >
                              ✕
                            </button>
                          </span>
                        </>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {indexStale && (
              <div className="composer-index-stale" role="status">
                <span>
                  Search index is stale ({indexStale.paths} paths changed).
                </span>
                <button type="button" onClick={rebuildStaleIndex}>
                  Rebuild
                </button>
                <button type="button" onClick={dismissIndexStale} aria-label="Dismiss index notice">
                  ✕
                </button>
              </div>
            )}
            <ContextSelector />
            <AttachmentsPanel />
            {smallModelAgent && (
              <div className="chat-small-warn" role="status">
                <span className="chat-small-warn-text">
                  Model reports ~{(modelMeta!.nParams / 1e9).toFixed(1)}B params — a compact
                  agent prompt is used. Agent mode is still available; a larger instruct model
                  may follow tools more reliably.
                </span>
                <button
                  type="button"
                  className="chat-small-warn-btn"
                  onClick={() => setMode("ask")}
                >
                  Switch to Ask
                </button>
              </div>
            )}
            {pendingPlan && !isProcessing && (
              <div className="plan-approval" role="group" aria-label="Plan approval">
                <span className="plan-approval-text">Plan ready — review it, then execute?</span>
                <button
                  type="button"
                  className="plan-approval-btn plan-approval-exec"
                  onClick={() => void executePlan()}
                >
                  Execute plan
                </button>
                <button
                  type="button"
                  className="plan-approval-btn"
                  onClick={() => {
                    setPendingPlan(null);
                    addActivity("Plan discarded", "status");
                  }}
                >
                  Discard
                </button>
              </div>
            )}
            <div className="composer-pill-footer">
              <div className="composer-pill-footer-left">
                <select
                  className={`composer-mode-select mode-select${smallModelAgent ? " mode-select-warn" : ""}`}
                  value={currentMode}
                  onChange={(e) => setMode(e.target.value)}
                  aria-label="Chat mode"
                >
                  <option value="auto">Auto</option>
                  <option value="agent">Agent</option>
                  <option value="ask">Ask</option>
                  <option value="plan">Plan</option>
                </select>
                <select
                  id="composer-tool-approval"
                  className="composer-mode-select composer-approval-select"
                  data-mode={approvalMode}
                  value={approvalMode}
                  onChange={(e) => changeApprovalMode(e.target.value as "ask" | "auto")}
                  title="Ask for approval or auto approve tool calls"
                  aria-label="Tool approval"
                >
                  <option value="ask">Ask approval</option>
                  <option value="auto">Auto approve</option>
                </select>
                {contextUsage && contextUsage.limit > 0 && (
                  <div
                    className={`chat-input-context-meter${contextUsage.overflow ? " overflow" : ""}`}
                    title={`Context usage ${contextUsage.usedPercent.toFixed(1)}% · ${contextUsage.totalTokens}/${contextUsage.limit} tokens · ${contextUsage.messageCount} messages`}
                  >
                    <span className="chat-input-context-label">Ctx</span>
                    <span className="chat-input-context-track">
                      {contextSegments.length > 0 ? (
                        contextSegments.map((seg) => (
                          <span
                            key={seg.name}
                            className="chat-input-context-seg"
                            style={{ width: `${seg.width}%`, background: seg.color }}
                            title={`${seg.name}`}
                          />
                        ))
                      ) : (
                        <span
                          className="chat-input-context-fill"
                          style={{ width: `${Math.min(100, contextUsage.usedPercent)}%` }}
                        />
                      )}
                    </span>
                    <span className="chat-input-context-nums">
                      {Math.round(contextUsage.usedPercent)}%
                    </span>
                  </div>
                )}
                {mcpToolCount > 0 && (
                  <button
                    type="button"
                    className="composer-mcp-count"
                    onClick={() => navigate("/settings#mcp")}
                    title={`${mcpToolCount} enabled MCP tool${mcpToolCount === 1 ? "" : "s"} — manage servers`}
                  >
                    MCP · {mcpToolCount}
                  </button>
                )}
                <button
                  type="button"
                  className="composer-model-btn"
                  onClick={() => navigate("/models")}
                  title="Open model settings"
                >
                  {modelName || "Select model"}
                </button>
                {currentMode === "agent" && (
                  <select
                    className="composer-mode-select mode-select"
                    value={customMode}
                    onChange={(e) => setCustomMode(e.target.value)}
                    aria-label="AI worker"
                    title="Run this turn as a built-in or custom specialist"
                  >
                    <option value="">Default worker</option>
                    {workers.map((worker) => (
                      <option key={worker.name} value={worker.name}>
                        {worker.name}
                        {worker.builtin ? "" : " (custom)"}
                      </option>
                    ))}
                  </select>
                )}
                {currentMode === "agent" && (
                  <select
                    className="composer-mode-select mode-select"
                    value={activeWorkflow}
                    onChange={(e) => {
                      const name = e.target.value;
                      setActiveWorkflow(name);
                      if (name) addActivity(`Workflow: ${name}`, "status");
                    }}
                    aria-label="Workflow"
                    title="Apply a reusable workflow directive and tool allow-list"
                  >
                    <option value="">No workflow</option>
                    {workflows.map((workflow) => (
                      <option key={workflow.name} value={workflow.name}>
                        {workflow.name}
                      </option>
                    ))}
                  </select>
                )}
                {currentMode === "agent" && (
                  <button
                    type="button"
                    className={`chat-icon-btn chat-icon-bg${runInBackground ? " active" : ""}`}
                    onClick={() => setRunInBackground(!runInBackground)}
                    aria-label="Background run"
                    aria-pressed={runInBackground}
                    title="Run detached: keep working after you navigate away. Track and abort it from the run timeline."
                  >
                    <span className="chat-icon-btn-text">BG</span>
                  </button>
                )}
              </div>
              <div className="composer-pill-footer-right">
                <button
                  type="button"
                  className={`composer-mic-btn${recording ? " recording" : ""}`}
                  onPointerDown={(e) => {
                    if (e.button !== 0) return;
                    e.preventDefault();
                    pttHeldRef.current = true;
                    void startDictation();
                  }}
                  onPointerUp={() => {
                    pttHeldRef.current = false;
                    if (recorderRef.current) stopDictation();
                  }}
                  onPointerLeave={() => {
                    pttHeldRef.current = false;
                    if (recorderRef.current) stopDictation();
                  }}
                  disabled={transcribing}
                  title="Hold to dictate"
                  aria-label="Voice input"
                >
                  {recording ? "■" : "🎤"}
                </button>
                {isProcessing ? (
                  <button
                    type="button"
                    className={`chat-icon-btn btn-pause${isPaused ? " active" : ""}`}
                    onClick={isPaused ? handleResume : handlePause}
                    title={isPaused ? "Resume the paused run" : "Pause after the current token"}
                    aria-label={isPaused ? "Resume" : "Pause"}
                  >
                    <span className="chat-icon-btn-label">{isPaused ? "▶" : "❚❚"}</span>
                    <span className="chat-icon-btn-text">{isPaused ? "Resume" : "Pause"}</span>
                  </button>
                ) : null}
                {isProcessing ? (
                  <button
                    type="button"
                    className="chat-icon-btn btn-cancel"
                    onClick={handleCancel}
                    title="Stop"
                    aria-label="Stop"
                  >
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
                      <rect x="6" y="6" width="12" height="12" rx="1" />
                    </svg>
                  </button>
                ) : null}
                <button
                  type="submit"
                  className="chat-icon-btn btn-send"
                  title="Send"
                  aria-label="Send"
                  disabled={!composerDraft.trim() && attachments.length === 0 && !isProcessing}
                >
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.25">
                    <path d="M12 19V5" />
                    <path d="m5 12 7-7 7 7" />
                  </svg>
                </button>
              </div>
            </div>
          </div>
        </form>
      </div>
    </>
  );

  return body;
}

export default ChatComposer;