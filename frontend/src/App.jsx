import { useCallback, useEffect, useRef, useState } from "react";
import { api, reportClientLog } from "./api.js";
import ChatView from "./components/ChatView.jsx";
import Composer from "./components/Composer.jsx";
import Sidebar from "./components/Sidebar.jsx";
import TopBar from "./components/TopBar.jsx";
import { X } from "./components/Icons.jsx";

const DEFAULT_SETTINGS = {
  provider: "ollama",
  model: "qwen3.5:4b",
  baseUrl: "http://localhost:11434",
  apiKey: "",
};

const DEFAULT_MODELS = {
  ollama: "qwen3.5:4b",
  google: "gemini-3.8-flash",
  groq: "qwen/qwen3-32b",
};

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem("searchpro-settings") || "{}");
    return { ...DEFAULT_SETTINGS, ...saved, apiKey: "" };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

function initialTheme() {
  const current = document.documentElement.dataset.theme;
  return current === "light" || current === "dark" ? current : "dark";
}

export default function App() {
  const [theme, setTheme] = useState(initialTheme);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settings, setSettings] = useState(loadSettings);
  const [chats, setChats] = useState([]);
  const [activeChat, setActiveChat] = useState(null);
  const [job, setJob] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [loadingChat, setLoadingChat] = useState(false);
  const [uploads, setUploads] = useState([]);
  const [uploadLoading, setUploadLoading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState("");
  const [warning, setWarning] = useState("");
  const [error, setError] = useState("");
  const scrollRef = useRef(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("searchpro-theme", theme);
    } catch {
      // Storage can be unavailable in private mode.
    }
  }, [theme]);

  useEffect(() => {
    const { apiKey: _apiKey, ...persisted } = settings;
    localStorage.setItem("searchpro-settings", JSON.stringify(persisted));
  }, [settings]);

  const refreshChats = useCallback(async () => {
    try {
      const data = await api.listChats();
      setChats(data.chats || []);
    } catch (err) {
      reportClientLog("warning", "list_chats_failed", { error: err.message });
    }
  }, []);

  useEffect(() => {
    refreshChats();
  }, [refreshChats]);

  const refreshUploads = useCallback(async (chatId) => {
    try {
      const data = await api.listUploads(chatId);
      setUploads(data.uploads || []);
    } catch (err) {
      setUploads([]);
    }
  }, []);

  useEffect(() => {
    setUploadMessage("");
    refreshUploads(activeChat?.id ?? null);
  }, [activeChat?.id, refreshUploads]);

  const uploadPdfs = async (files) => {
    if (!files || files.length === 0) return;
    setUploadLoading(true);
    setUploadMessage("");
    try {
      const result = await api.uploadPdfs(files, activeChat?.id ?? null);
      const messages = [];
      for (const upload of result.uploads || []) {
        if (upload.warning) messages.push(`${upload.filename}: ${upload.warning}`);
      }
      for (const errorText of result.errors || []) messages.push(errorText);
      setUploadMessage(messages.join(" "));
      await refreshUploads(activeChat?.id ?? null);
    } catch (err) {
      setUploadMessage(err.message);
    } finally {
      setUploadLoading(false);
    }
  };

  const removeUpload = async (uploadId) => {
    setUploadMessage("");
    try {
      await api.deleteUpload(uploadId);
      await refreshUploads(activeChat?.id ?? null);
    } catch (err) {
      setUploadMessage(err.message);
    }
  };

  const jobId = job?.id;

  useEffect(() => {
    if (!jobId) return undefined;
    let stopped = false;
    let timer = null;

    const poll = async () => {
      try {
        const snapshot = await api.getJob(jobId);
        if (stopped) return;
        const warningMessages = (snapshot.warnings || [])
          .map((item) => item?.message)
          .filter(Boolean);
        if (warningMessages.length > 0) {
          setWarning(warningMessages.join(" "));
        }
        if (snapshot.done) {
          if (snapshot.result?.chat) {
            setActiveChat(snapshot.result.chat);
            setError("");
            refreshChats();
          } else if (snapshot.quota_exhausted) {
            setError(
              snapshot.message ||
                "The model provider quota or token limit has been reached. Check your provider usage, then try again later.",
            );
          } else if (snapshot.cancelled) {
            setError(
              snapshot.kind === "plan"
                ? "Plan stopped. No plan was saved."
                : "Research stopped. No report was saved.",
            );
          } else if (snapshot.error) {
            setError(snapshot.error);
          }
          setJob(null);
          return;
        }
        setJob((current) =>
          current && current.id === jobId ? { ...current, snapshot } : current,
        );
        timer = window.setTimeout(poll, 400);
      } catch (err) {
        if (stopped) return;
        setError(err.message);
        setJob(null);
      }
    };

    poll();
    return () => {
      stopped = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [jobId, refreshChats]);

  const activeKey = activeChat?.id ?? null;
  const turnCount = activeChat?.messages?.length ?? 0;
  const planStamp = activeChat?.plan?.created_at || "";
  const progressStage = job?.snapshot?.current_agent || job?.snapshot?.status || "";

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [activeKey, turnCount, planStamp, job?.id, job?.kind, progressStage]);

  const missingApiKey = () =>
    settings.provider !== "ollama" && !settings.apiKey.trim();

  const providerPayload = () => ({
    provider: settings.provider,
    model: (settings.model || DEFAULT_MODELS[settings.provider]).trim(),
    base_url:
      settings.provider === "ollama"
        ? (settings.baseUrl || "http://localhost:11434").trim()
        : undefined,
    api_key: settings.provider === "ollama" ? undefined : settings.apiKey.trim(),
  });

  const startResearch = async (rawQuestion) => {
    const question = rawQuestion.trim();
    if (!question || job || submitting) return;
    if (missingApiKey()) {
      setError(
        `Please enter your ${settings.provider === "google" ? "Google" : "Groq"} API key in Model settings.`,
      );
      return;
    }
    setError("");
    setWarning("");
    setSubmitting(true);
    const payload = {
      question,
      ...providerPayload(),
      chat_id: activeChat?.id ?? null,
      upload_ids: uploads.map((upload) => upload.id),
    };
    try {
      const response = await api.startResearch(payload);
      setJob({
        id: response.job_id,
        kind: "research",
        question,
        chatId: activeChat?.id ?? null,
        startedAt: Date.now(),
        snapshot: {
          status: "queued",
          progress: 0,
          current_agent: "",
          message: "Starting research...",
          queue_position: 0,
        },
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const startPlan = async () => {
    if (!activeChat || job || submitting) return;
    if (missingApiKey()) {
      setError(
        `Please enter your ${settings.provider === "google" ? "Google" : "Groq"} API key in Model settings.`,
      );
      return;
    }
    setError("");
    setSubmitting(true);
    try {
      const response = await api.startPlan(activeChat.id, providerPayload());
      setJob({
        id: response.job_id,
        kind: "plan",
        chatId: activeChat.id,
        startedAt: Date.now(),
        snapshot: {
          status: "queued",
          progress: 0,
          current_agent: "",
          message: "Preparing your research plan...",
          queue_position: 0,
        },
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const cancelJob = async () => {
    if (!job?.id) return;
    try {
      const snapshot = await api.cancelJob(job.id);
      setJob((current) => (current && current.id === job.id ? { ...current, snapshot } : current));
    } catch (err) {
      setError(err.message);
    }
  };

  const openChat = async (chatId) => {
    if (job || submitting) return;
    setSidebarOpen(false);
    setLoadingChat(true);
    setError("");
    try {
      const chat = await api.getChat(chatId);
      setActiveChat(chat);
    } catch (err) {
      setError(err.message);
      refreshChats();
    } finally {
      setLoadingChat(false);
    }
  };

  const newResearch = () => {
    if (job || submitting) return;
    setSidebarOpen(false);
    setActiveChat(null);
    setError("");
  };

  const renameChat = async (chatId, topic) => {
    try {
      const updated = await api.renameChat(chatId, topic);
      setChats((current) =>
        current.map((chat) => (chat.id === chatId ? { ...chat, topic: updated.topic } : chat)),
      );
      setActiveChat((current) =>
        current && current.id === chatId ? { ...current, topic: updated.topic } : current,
      );
    } catch (err) {
      setError(err.message);
    }
  };

  const deleteChat = async (chatId) => {
    try {
      await api.deleteChat(chatId);
      setChats((current) => current.filter((chat) => chat.id !== chatId));
      setActiveChat((current) => (current && current.id === chatId ? null : current));
    } catch (err) {
      setError(err.message);
    }
  };

  const busy = Boolean(job) || submitting;

  return (
    <div className="app">
      {sidebarOpen && (
        <div
          className="sidebar-backdrop"
          aria-hidden="true"
          onClick={() => setSidebarOpen(false)}
        />
      )}
      <Sidebar
        open={sidebarOpen}
        chats={chats}
        activeChatId={activeChat?.id ?? null}
        busy={busy}
        settings={settings}
        uploads={uploads}
        uploadLoading={uploadLoading}
        uploadMessage={uploadMessage}
        onSettingsChange={setSettings}
        onUploadPdfs={uploadPdfs}
        onRemoveUpload={removeUpload}
        onNew={newResearch}
        onSelect={openChat}
        onRename={renameChat}
        onDelete={deleteChat}
      />
      <main className="main">
        <TopBar
          activeChat={activeChat}
          theme={theme}
          onToggleTheme={() => setTheme((current) => (current === "dark" ? "light" : "dark"))}
          onOpenSidebar={() => setSidebarOpen(true)}
        />
        {error && (
          <div className="banner" role="alert">
            <span>{error}</span>
            <button type="button" aria-label="Dismiss message" onClick={() => setError("")}>
              <X size={16} />
            </button>
          </div>
        )}
        {warning && (
          <div className="banner warning" role="status">
            <span>{warning}</span>
            <button
              type="button"
              aria-label="Dismiss warning"
              onClick={() => setWarning("")}
            >
              <X size={16} />
            </button>
          </div>
        )}
        <div className="chat-scroll" ref={scrollRef}>
          <ChatView
            activeChat={activeChat}
            job={job}
            loading={loadingChat}
            busy={busy}
            onSuggestion={startResearch}
            onCancel={cancelJob}
            onPlan={startPlan}
          />
        </div>
        <Composer disabled={busy} followUp={Boolean(activeChat)} onSubmit={startResearch} />
      </main>
    </div>
  );
}
