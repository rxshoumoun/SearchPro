import { useEffect, useRef, useState } from "react";
import { unwrapMarkdown } from "../citations.js";
import { BookOpen, Check, Copy, Download, Sparkles, Stop } from "./Icons.jsx";
import MarkdownReport from "./MarkdownReport.jsx";

function downloadText(filename, text, mimeType) {
  const blob = new Blob([text], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function fileBase(topic) {
  const cleaned = String(topic || "plan")
    .replace(/[^A-Za-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return cleaned.slice(0, 60) || "plan";
}

export default function ResearchPlan({ chat, job, busy, onPlan, onCancel }) {
  const [copied, setCopied] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const timerRef = useRef(null);
  const plan = chat?.plan || null;
  const planning = Boolean(job && job.kind === "plan" && job.chatId === chat?.id);

  useEffect(() => {
    if (!planning) return undefined;
    const started = job?.startedAt || Date.now();
    const update = () =>
      setElapsed(Math.max(0, Math.floor((Date.now() - started) / 1000)));
    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [planning, job?.startedAt]);

  useEffect(() => () => window.clearTimeout(timerRef.current), []);

  if (!chat) return null;

  if (planning) {
    const snapshot = job.snapshot || {};
    const message = snapshot.message || "Preparing your research plan...";
    return (
      <section className="report-card plan-card plan-card-pending" aria-label="Research plan progress">
        <header className="report-header">
          <div className="report-heading">
            <span className="report-icon plan-icon">
              <BookOpen size={15} />
            </span>
            <div className="report-titles">
              <span className="report-title">Further research plan</span>
              <span className="report-meta">Guidance only · not performing the research</span>
            </div>
          </div>
          <button
            type="button"
            className="stop-button"
            onClick={onCancel}
            disabled={Boolean(snapshot.cancel_requested)}
          >
            <Stop size={11} />
            {snapshot.cancel_requested ? "Stopping..." : "Stop"}
          </button>
        </header>
        <div className="plan-progress">
          <span className="spinner" aria-hidden="true" />
          <span className="plan-progress-message">{message}</span>
          <span className="progress-time">{elapsed}s</span>
        </div>
        {snapshot.partial_output && (
          <pre className="partial-output plan-partial">{snapshot.partial_output}</pre>
        )}
      </section>
    );
  }

  if (!plan) {
    return (
      <section className="plan-cta" aria-label="Research plan">
        <span className="plan-cta-icon">
          <BookOpen size={18} />
        </span>
        <div className="plan-cta-text">
          <strong>Go deeper: build a research plan</strong>
          <span>
            Get step-by-step guidance to frame a problem statement, compare methods,
            and plan the work. For M.Tech/PhD students, scholars, and independent
            researchers. Guidance only — it does not do the research for you.
          </span>
        </div>
        <button
          type="button"
          className="plan-cta-button"
          onClick={onPlan}
          disabled={busy}
        >
          <Sparkles size={14} />
          Create research plan
        </button>
      </section>
    );
  }

  const content = unwrapMarkdown(plan.content || "");

  const handleCopy = () => {
    if (!navigator.clipboard) return;
    navigator.clipboard
      .writeText(content)
      .then(() => {
        setCopied(true);
        window.clearTimeout(timerRef.current);
        timerRef.current = window.setTimeout(() => setCopied(false), 1600);
      })
      .catch(() => {});
  };

  return (
    <article className="report-card plan-card">
      <header className="report-header">
        <div className="report-heading">
          <span className="report-icon plan-icon">
            <BookOpen size={15} />
          </span>
          <div className="report-titles">
            <span className="report-title">Further research plan</span>
            <span className="report-meta">
              Guidance only
              {plan.created_at ? ` · ${plan.created_at}` : ""}
            </span>
          </div>
        </div>
        <div className="report-actions">
          <button
            type="button"
            className="action-button"
            onClick={onPlan}
            disabled={busy}
            title="Regenerate research plan"
            aria-label="Regenerate research plan"
          >
            <Sparkles size={14} />
            <span>Regenerate</span>
          </button>
          <button
            type="button"
            className={`action-button ${copied ? "copied" : ""}`}
            onClick={handleCopy}
            aria-label={copied ? "Copied plan" : "Copy plan"}
            title="Copy plan"
          >
            {copied ? <Check size={14} /> : <Copy size={14} />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
          <button
            type="button"
            className="action-button"
            onClick={() =>
              downloadText(`${fileBase(chat.topic)}_research_plan.md`, content, "text/markdown")
            }
            title="Download plan as Markdown"
            aria-label="Download plan as Markdown"
          >
            <Download size={14} />
            <span>.md</span>
          </button>
          <button
            type="button"
            className="action-button"
            onClick={() =>
              downloadText(`${fileBase(chat.topic)}_research_plan.txt`, content, "text/plain")
            }
            title="Download plan as plain text"
            aria-label="Download plan as plain text"
          >
            <Download size={14} />
            <span>.txt</span>
          </button>
        </div>
      </header>

      <MarkdownReport
        markdown={plan.content || ""}
        citations={plan.citations}
        anchorPrefix="plan"
      />
    </article>
  );
}
