import { useEffect, useState } from "react";
import { api } from "../api.js";
import { Download, Menu, Moon, Sun } from "./Icons.jsx";

export default function TopBar({ activeChat, theme, onToggleTheme, onOpenSidebar }) {
  const isDark = theme === "dark";
  const turns = activeChat?.messages?.length || activeChat?.turn_count || 0;
  const [checkpoint, setCheckpoint] = useState("all");

  useEffect(() => {
    setCheckpoint("all");
  }, [activeChat?.id, turns]);

  const pdfHref = activeChat
    ? api.exportUrl(
        activeChat.id,
        "pdf",
        checkpoint === "all" ? undefined : Number(checkpoint),
      )
    : "#";
  const pdfTitle =
    checkpoint === "all"
      ? "Download all reports in this chat as one PDF"
      : `Download reports 1 to ${checkpoint} as one PDF`;

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="icon-button menu-button"
          onClick={onOpenSidebar}
          aria-label="Open sidebar"
        >
          <Menu size={20} />
        </button>
        <div className="topbar-titles">
          <h1 className="topbar-title" title={activeChat?.topic || "New research"}>
            {activeChat ? activeChat.topic : "New research"}
          </h1>
          {activeChat && (
            <span className="topbar-meta">
              {turns > 1 ? `${turns} turns` : "1 turn"}
            </span>
          )}
        </div>
      </div>

      <div className="topbar-actions">
        {activeChat && (
          <div className="export-group">
            {turns > 1 && (
              <select
                className="export-select"
                value={checkpoint}
                aria-label="PDF report checkpoint"
                title="Choose which reports the PDF includes"
                onChange={(event) => setCheckpoint(event.target.value)}
              >
                <option value="all">All reports ({turns})</option>
                {Array.from({ length: turns }, (_, i) => (
                  <option key={i} value={String(i + 1)}>
                    Up to report {i + 1}
                  </option>
                ))}
              </select>
            )}
            <a
              className="export-link"
              href={pdfHref}
              download
              title={pdfTitle}
              aria-label={pdfTitle}
            >
              <Download size={14} />
              <span>PDF</span>
            </a>
            <a
              className="export-link"
              href={api.exportUrl(activeChat.id, "md")}
              download
              title="Download latest report as Markdown"
            >
              <Download size={14} />
              <span>Markdown</span>
            </a>
            <a
              className="export-link"
              href={api.exportUrl(activeChat.id, "txt")}
              download
              title="Download latest report as plain text"
            >
              <Download size={14} />
              <span>Text</span>
            </a>
          </div>
        )}
        <button
          type="button"
          className="theme-toggle"
          onClick={onToggleTheme}
          aria-label={`Switch to ${isDark ? "light" : "dark"} theme`}
          title={`Switch to ${isDark ? "light" : "dark"} theme`}
        >
          {isDark ? <Sun size={15} /> : <Moon size={15} />}
          <span>{isDark ? "Light" : "Dark"}</span>
        </button>
      </div>
    </header>
  );
}
