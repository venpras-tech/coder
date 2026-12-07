import "./PermissionPrompt.css";

function HitlGateway({
  reason,
  onApprove,
  onDeny,
}: {
  reason: string;
  onApprove: () => void;
  onDeny: () => void;
}) {
  return (
    <div className="chat-inline-prompt chat-approval" role="group" aria-label="Human-in-the-loop approval">
      <div className="prompt-head">
        <span className="prompt-badge">HITL gate</span>
      </div>
      <h3 className="chat-approval-title">Agent requested approval</h3>
      <p className="chat-approval-reason">
        {reason || "The agent is waiting for your decision to continue."}
      </p>
      <div className="chat-approval-actions">
        <button type="button" className="chat-approval-action approve" onClick={onApprove}>
          ✓ Approve Action
        </button>
        <button type="button" className="chat-approval-action deny" onClick={onDeny}>
          ✕ Deny / Reroute
        </button>
      </div>
      <p className="chat-approval-note">Answer here in the transcript to continue.</p>
    </div>
  );
}

export default HitlGateway;
