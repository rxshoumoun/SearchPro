import { useMemo, useState } from "react";
import {
  ChevronDown,
  FileText,
  Pencil,
  Plus,
  Search,
  Settings,
  Sparkles,
  Trash,
  X,
} from "./Icons.jsx";

const PROVIDERS = [
  { value: "ollama", label: "Ollama (local)" },
  { value: "google", label: "Google Gemini" },
  { value: "groq", label: "Groq Cloud" },
];

const DEFAULT_MODELS = {
  ollama: "qwen3.5:4b",
  google: "gemini-3.8-flash",
  groq: "qwen/qwen3-32b",
};

export default function Sidebar({
  open,
  chats,
  activeChatId,
  busy,
  settings,
  uploads,
  uploadLoading,
  uploadMessage,
  onSettingsChange,
  onUploadPdfs,
  onRemoveUpload,
  onNew,
  onSelect,
  onRename,
  onDelete,
}) {
  const [editingId, setEditingId] = useState(null);
  const [editingValue, setEditingValue] = useState("");
  const [query, setQuery] = useState("");

  const filteredChats = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return chats;
    return chats.filter((chat) => String(chat.topic || "").toLowerCase().includes(needle));
  }, [chats, query]);

  const updateSetting = (key, value) => {
    onSettingsChange({ ...settings, [key]: value });
  };

  const changeProvider = (provider) => {
    onSettingsChange({
      ...settings,
      provider,
      model: DEFAULT_MODELS[provider] || settings.model,
    });
  };

  const startRename = (chat) => {
    setEditingId(chat.id);
    setEditingValue(chat.topic);
  };

  const saveRename = async (chatId) => {
    const topic = editingValue.trim();
    if (!topic) return;
    await onRename(chatId, topic);
    setEditingId(null);
  };

  const handlePdfChange = async (event) => {
    const files = Array.from(event.target.files || []);
    event.target.value = "";
    if (files.length === 0) return;
    await onUploadPdfs(files);
  };

  return (
    <aside className={`sidebar ${open ? "open" : ""}`}>
      <div className="brand">
        <span className="brand-mark">
          <Sparkles size={17} />
        </span>
        <span className="brand-text">
          <span className="brand-name">SearchPro</span>
          <span className="brand-sub">Local-first research</span>
        </span>
      </div>

      <button type="button" className="new-button" onClick={onNew} disabled={busy}>
        <Plus size={16} />
        <span>New research</span>
      </button>

      <div className="sidebar-search">
        <Search size={15} />
        <input
          type="search"
          value={query}
          placeholder="Search chats"
          aria-label="Search chats"
          onChange={(event) => setQuery(event.target.value)}
        />
      </div>

      <div className="section-title">
        <span>Recent chats</span>
        {chats.length > 0 && <span className="section-count">{chats.length}</span>}
      </div>

      <div className="chat-list">
        {chats.length === 0 && <p className="muted">No chats yet.</p>}
        {chats.length > 0 && filteredChats.length === 0 && (
          <p className="muted">No chats match your search.</p>
        )}
        {filteredChats.map((chat) => (
          <div
            key={chat.id}
            className={`chat-item ${chat.id === activeChatId ? "active" : ""}`}
          >
            {editingId === chat.id ? (
              <form
                className="rename-form"
                onSubmit={(event) => {
                  event.preventDefault();
                  saveRename(chat.id);
                }}
              >
                <input
                  type="text"
                  value={editingValue}
                  autoFocus
                  aria-label="Chat name"
                  onChange={(event) => setEditingValue(event.target.value)}
                />
                <button type="submit" aria-label="Save name">
                  ✓
                </button>
                <button type="button" aria-label="Cancel rename" onClick={() => setEditingId(null)}>
                  <X size={14} />
                </button>
              </form>
            ) : (
              <>
                <button
                  type="button"
                  className="chat-select"
                  disabled={busy}
                  title={chat.topic}
                  onClick={() => onSelect(chat.id)}
                >
                  <span className="chat-topic">{chat.topic}</span>
                  <span className="chat-meta">
                    {chat.turn_count > 1 ? `${chat.turn_count} turns` : chat.date}
                  </span>
                </button>
                <div className="chat-item-actions">
                  <button
                    type="button"
                    aria-label="Rename chat"
                    title="Rename"
                    disabled={busy}
                    onClick={() => startRename(chat)}
                  >
                    <Pencil size={13} />
                  </button>
                  <button
                    type="button"
                    aria-label="Delete chat"
                    title="Delete"
                    disabled={busy}
                    onClick={() => {
                      if (window.confirm(`Delete "${chat.topic}"? This cannot be undone.`)) {
                        onDelete(chat.id);
                      }
                    }}
                  >
                    <Trash size={13} />
                  </button>
                </div>
              </>
            )}
          </div>
        ))}
      </div>

      <div className="sidebar-tools">
        <details className="sidebar-panel settings">
          <summary>
            <span className="panel-title">
              <Settings size={15} />
              Model settings
            </span>
            <ChevronDown size={14} className="panel-chevron" />
          </summary>
          <div className="settings-grid">
            <label>
              Provider
              <select
                value={settings.provider}
                onChange={(event) => changeProvider(event.target.value)}
              >
                {PROVIDERS.map((provider) => (
                  <option key={provider.value} value={provider.value}>
                    {provider.label}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Model
              <input
                type="text"
                value={settings.model}
                placeholder={DEFAULT_MODELS[settings.provider]}
                onChange={(event) => updateSetting("model", event.target.value)}
              />
            </label>

            {settings.provider === "ollama" && (
              <label>
                Ollama URL
                <input
                  type="text"
                  value={settings.baseUrl}
                  onChange={(event) => updateSetting("baseUrl", event.target.value)}
                />
              </label>
            )}

            {settings.provider !== "ollama" && (
              <label>
                API key
                <input
                  type="password"
                  value={settings.apiKey}
                  autoComplete="off"
                  placeholder={`${settings.provider === "google" ? "Google" : "Groq"} API key`}
                  onChange={(event) => updateSetting("apiKey", event.target.value)}
                />
              </label>
            )}
          </div>
        </details>

        <details className="sidebar-panel pdf-panel">
          <summary>
            <span className="panel-title">
              <FileText size={15} />
              Attach PDFs
              {uploads.length > 0 && (
                <span className="section-count">{uploads.length}</span>
              )}
            </span>
            <ChevronDown size={14} className="panel-chevron" />
          </summary>
          <div className="pdf-body">
            <input
              type="file"
              accept="application/pdf,.pdf"
              multiple
              aria-label="Upload PDFs"
              disabled={uploadLoading || busy}
              onChange={handlePdfChange}
            />
            {uploadLoading && <p className="muted">Reading PDFs...</p>}
            {uploadMessage && <p className="pdf-warning">{uploadMessage}</p>}
            {uploads.length > 0 && (
              <ul className="upload-list">
                {uploads.map((upload) => (
                  <li className="upload-item" key={upload.id}>
                    <span className="upload-name" title={upload.filename}>
                      {upload.filename}
                    </span>
                    {upload.char_count === 0 && (
                      <span className="upload-empty" title="No text found in this PDF">
                        No text
                      </span>
                    )}
                    <button
                      type="button"
                      className="upload-remove"
                      aria-label={`Remove ${upload.filename}`}
                      title="Remove PDF"
                      disabled={busy}
                      onClick={() => onRemoveUpload(upload.id)}
                    >
                      <X size={12} />
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <p className="pdf-hint">
              Uploaded PDFs are used as top-priority academic sources in research.
            </p>
          </div>
        </details>
      </div>

      <div className="sidebar-footer">
        <span className="status-dot" />
        SearchPro v2 · FastAPI + React
      </div>
    </aside>
  );
}
