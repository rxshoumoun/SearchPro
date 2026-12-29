import { useEffect, useState } from "react";
import { Stop } from "./Icons.jsx";

const STAGES = [
  { id: "researcher", label: "Researcher" },
  { id: "analyst", label: "Analyst" },
  { id: "writer", label: "Writer" },
];

function stageState(stageIndex, snapshot) {
  if (snapshot.done && snapshot.cancelled) return "stopped";
  if (snapshot.progress >= 1 || snapshot.done) return "done";
  if (snapshot.cancelled) return "stopped";
  const currentIndex = STAGES.findIndex((stage) => stage.id === snapshot.current_agent);
  if (currentIndex === -1) return stageIndex === 0 ? "active" : "waiting";
  if (stageIndex < currentIndex) return "done";
  if (stageIndex === currentIndex) return "active";
  return "waiting";
}

export default function ProgressPanel({ snapshot, startedAt, onCancel }) {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    if (snapshot.done) return undefined;
    const update = () =>
      setElapsed(Math.max(0, Math.floor((Date.now() - (startedAt || Date.now())) / 1000)));
    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [snapshot.done, startedAt]);

  const progress = Math.round((snapshot.progress || 0) * 100);
  const message =
    snapshot.status === "queued" && snapshot.queue_position > 0
      ? `Queued... position ${snapshot.queue_position}`
      : snapshot.message || "Starting research...";

  return (
    <div className="progress-panel">
      <div className="stage-row">
        {STAGES.map((stage, stageIndex) => (
          <div key={stage.id} className={`stage ${stageState(stageIndex, snapshot)}`}>
            <span className="stage-dot" />
            <span className="stage-label">{stage.label}</span>
          </div>
        ))}
      </div>

      <div
        className="progress-bar"
        role="progressbar"
        aria-label="Research progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progress}
      >
        <div className="progress-fill" style={{ width: `${progress}%` }} />
      </div>

      <div className="progress-meta">
        <span className="progress-message">{message}</span>
        <span className="progress-time">{elapsed}s</span>
        {!snapshot.done && (
          <button
            type="button"
            className="stop-button"
            onClick={onCancel}
            disabled={snapshot.cancel_requested}
          >
            <Stop size={11} />
            {snapshot.cancel_requested ? "Stopping..." : "Stop"}
          </button>
        )}
      </div>

      {snapshot.partial_output && (
        <div className="partial-wrap">
          <span className="partial-label">Live output</span>
          <pre className="partial-output">{snapshot.partial_output}</pre>
        </div>
      )}
    </div>
  );
}
