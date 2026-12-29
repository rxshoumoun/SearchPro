import { useEffect, useRef, useState } from "react";
import { Check, Copy, Download, Sparkles } from "./Icons.jsx";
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
  const cleaned = String(topic || "report")
    .replace(/[^A-Za-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return cleaned.slice(0, 60) || "report";
}

export default function ReportCard({ turn, topic, index }) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef(null);

  useEffect(() => () => window.clearTimeout(timerRef.current), []);

  const report = turn.report || "";
  const anchorPrefix = turn.id || `turn-${index}`;

  const handleCopy = () => {
    if (!navigator.clipboard) return;
    navigator.clipboard
      .writeText(report)
      .then(() => {
        setCopied(true);
        window.clearTimeout(timerRef.current);
        timerRef.current = window.setTimeout(() => setCopied(false), 1600);
      })
      .catch(() => {});
  };

  return (
    <article className="report-card">
      <header className="report-header">
        <div className="report-heading">
          <span className="report-icon">
            <Sparkles size={15} />
          </span>
          <div className="report-titles">
            <span className="report-title">Research report</span>
            <span className="report-meta">
              Report {index + 1}
              {turn.created_at ? ` · ${turn.created_at}` : ""}
            </span>
          </div>
        </div>
        <div className="report-actions">
          <button
            type="button"
            className={`action-button ${copied ? "copied" : ""}`}
            onClick={handleCopy}
            aria-label={copied ? "Copied report" : "Copy report"}
            title="Copy report"
          >
            {copied ? <Check size={14} /> : <Copy size={14} />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
          <button
            type="button"
            className="action-button"
            onClick={() => downloadText(`${fileBase(topic)}_report.md`, report, "text/markdown")}
            title="Download as Markdown"
            aria-label="Download as Markdown"
          >
            <Download size={14} />
            <span>.md</span>
          </button>
          <button
            type="button"
            className="action-button"
            onClick={() => downloadText(`${fileBase(topic)}_report.txt`, report, "text/plain")}
            title="Download as plain text"
            aria-label="Download as plain text"
          >
            <Download size={14} />
            <span>.txt</span>
          </button>
        </div>
      </header>

      <MarkdownReport
        markdown={report}
        citations={turn.citations}
        anchorPrefix={anchorPrefix}
      />
    </article>
  );
}
