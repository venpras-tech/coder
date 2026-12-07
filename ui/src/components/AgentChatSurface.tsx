import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useAgentSettings, useChat } from "../context/AppContext";
import { useAgentStreamContext } from "../context/AgentStreamContext";
import HitlGateway from "./chat/HitlGateway";
import AgentTimeline from "./chat/AgentTimeline";
import RunBoard from "./chat/RunBoard";
import { PermissionPrompt, QuestionPrompt } from "./chat/PermissionPrompt";
import EditReviewPanel from "./chat/EditReviewPanel";
import WorkspaceChangesCard from "./chat/WorkspaceChangesCard";
import TaskChecklist from "./chat/TaskChecklist";
import MessageList, { type ChatMessage, type LiveToolState } from "./MessageList";
import { formatDurationHMS } from "../lib/formatDuration";

interface AgentChatSurfaceProps {
  messages: ChatMessage[];
  liveTools: Record<string, LiveToolState>;
  scrollClassName: string;
  emptyState: ReactNode;
  children?: ReactNode;
}

function AgentChatSurface({
  messages,
  liveTools,
  scrollClassName,
  emptyState,
  children,
}: AgentChatSurfaceProps) {
  const { isProcessing } = useChat();
  const { yolo } = useAgentSettings();
  const {
    hitlGate,
    resolveGate,
    permission,
    respondPermission,
    question,
    respondQuestion,
    pendingEdits,
    applyEditGroup,
    planSteps,
    todos,
    subtasks,
    subagentRuns,
    bgTasks,
    toolParseErrors,
    abortBackgroundTask,
  } = useAgentStreamContext();
  const [boardOpen, setBoardOpen] = useState(false);
  const hasRuns = subagentRuns.length > 0 || bgTasks.length > 0;
  const totalElapsedMs = useMemo(
    () => messages.reduce((sum, m) => sum + (m.done?.elapsedMs ?? 0), 0),
    [messages],
  );

  // "Auto approve" resolves the interactive gates the backend still emits
  // (policy asks, model HITL markers and proposed edits) without waiting for
  // the user. Conflicts/failures stay visible for an explicit decision.
  const autoAppliedEdits = useRef<Set<string>>(new Set());
  useEffect(() => {
    if (!yolo) {
      autoAppliedEdits.current.clear();
      return;
    }
    if (hitlGate?.requestId) void resolveGate(true);
    if (permission) void respondPermission("allow_once");
    for (const group of pendingEdits) {
      if (autoAppliedEdits.current.has(group.id)) continue;
      if (group.edits.some((e) => e.status === "conflict" || e.status === "failed")) continue;
      const ids = group.edits.filter((e) => e.status === "pending").map((e) => e.id);
      if (ids.length === 0) continue;
      autoAppliedEdits.current.add(group.id);
      void applyEditGroup(group.id, ids);
    }
    const stillPending = new Set(
      pendingEdits
        .filter((g) => g.edits.some((e) => e.status === "pending"))
        .map((g) => g.id),
    );
    autoAppliedEdits.current = new Set(
      [...autoAppliedEdits.current].filter((id) => stillPending.has(id)),
    );
  }, [
    yolo,
    hitlGate,
    resolveGate,
    permission,
    respondPermission,
    pendingEdits,
    applyEditGroup,
  ]);

  // These are conversation turns, not overlays: they render inside the
  // message list footer so the surrounding transcript stays readable.
  const inlinePrompts = (
    <>
      {hitlGate && (
        <HitlGateway
          reason={hitlGate.reason}
          onApprove={() => void resolveGate(true)}
          onDeny={() => void resolveGate(false)}
        />
      )}
      {permission && (
        <PermissionPrompt request={permission} onDecide={(d) => void respondPermission(d)} />
      )}
      {question && <QuestionPrompt request={question} onAnswer={(a) => void respondQuestion(a)} />}
    </>
  );

  return (
    <div className="agent-chat-surface">
      {children}
      <AgentTimeline
        planSteps={planSteps}
        subtasks={subtasks}
        subagentRuns={subagentRuns}
        todos={todos}
        bgTasks={bgTasks}
        toolParseErrors={toolParseErrors}
        onAbortBackground={(id) => void abortBackgroundTask(id)}
        onViewLog={() => {}}
      />
      <EditReviewPanel />
      <WorkspaceChangesCard />
      {hasRuns && boardOpen && (
        <RunBoard
          subagentRuns={subagentRuns}
          bgTasks={bgTasks}
          onAbortBackground={(id) => void abortBackgroundTask(id)}
          onClose={() => setBoardOpen(false)}
        />
      )}
      {hasRuns && !boardOpen && (
        <button
          type="button"
          className="run-board-reopen"
          onClick={() => setBoardOpen(true)}
          title="Show the multiplexed run board"
        >
          Runs · {subagentRuns.length + bgTasks.length}
        </button>
      )}
      <div className={`agent-chat-messages ${scrollClassName}`}>
        {totalElapsedMs > 0 && (
          <div className="chat-total-time" title="Total time taken by finished responses in this chat">
            <span>Total time</span>
            <strong>{formatDurationHMS(totalElapsedMs)}</strong>
          </div>
        )}
        {messages.length === 0 ? (
          <div className="agent-chat-messages-viewport">
            {inlinePrompts}
            {emptyState}
          </div>
        ) : (
          <div className="agent-chat-messages-viewport">
            {(isProcessing || todos.some((t) => !t.done)) && todos.length > 0 && (
              <TaskChecklist items={todos} />
            )}
            <MessageList
              messages={messages}
              liveTools={liveTools}
              scrollClassName="agent-chat-messages-inner"
              chatFooter={inlinePrompts}
            />
          </div>
        )}
      </div>
    </div>
  );
}

export default AgentChatSurface;
