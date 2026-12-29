import ReportCard from "./ReportCard.jsx";
import ProgressPanel from "./ProgressPanel.jsx";
import ResearchPlan from "./ResearchPlan.jsx";
import {
  ArrowUp,
  BookOpen,
  Globe,
  MessageSquare,
  Sparkles,
} from "./Icons.jsx";

const SUGGESTIONS = [
  {
    label: "Explore a topic",
    prompt: "Research the latest advances in renewable energy",
    icon: Globe,
  },
  {
    label: "Compare ideas",
    prompt: "Compare local and cloud AI models",
    icon: MessageSquare,
  },
  {
    label: "Explain with sources",
    prompt: "Explain how retrieval-augmented generation works",
    icon: BookOpen,
  },
  {
    label: "Find reliable facts",
    prompt: "What are the most reliable sources on climate change?",
    icon: Sparkles,
  },
];

export default function ChatView({
  activeChat,
  job,
  loading,
  busy,
  onSuggestion,
  onCancel,
  onPlan,
}) {
  if (loading) {
    return (
      <div className="loading-state">
        <span className="spinner" aria-hidden="true" />
        <span>Loading conversation...</span>
      </div>
    );
  }

  if (!activeChat && !job) {
    return (
      <div className="empty-state">
        <div className="hero">
          <span className="hero-badge">
            <Sparkles size={14} />
            AI research assistant
          </span>
          <h1 className="hero-title">
            What do you want to <span className="hero-gradient">understand</span>?
          </h1>
          <p className="hero-subtitle">
            SearchPro searches the web, reads the sources, and writes a cited report.
            Ask a follow-up in the same chat to go deeper.
          </p>
          <div className="suggestions">
            {SUGGESTIONS.map((suggestion) => {
              const SuggestionIcon = suggestion.icon;
              return (
                <button
                  key={suggestion.label}
                  type="button"
                  className="suggestion"
                  onClick={() => onSuggestion(suggestion.prompt)}
                >
                  <span className="suggestion-icon">
                    <SuggestionIcon size={18} />
                  </span>
                  <span className="suggestion-text">
                    <strong>{suggestion.label}</strong>
                    <span>{suggestion.prompt}</span>
                  </span>
                  <span className="suggestion-arrow">
                    <ArrowUp size={15} />
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    );
  }

  const turns = activeChat?.messages || [];
  const chatId = activeChat?.id ?? null;
  const showPending = Boolean(job && job.kind !== "plan" && job.chatId === chatId);

  return (
    <div className="chat-view">
      {turns.map((turn, index) => (
        <section className="turn" key={turn.id || index}>
          <div className="user-row">
            <div className="user-bubble">{turn.question}</div>
          </div>
          <ReportCard turn={turn} topic={activeChat?.topic} index={index} />
        </section>
      ))}

      {showPending && (
        <section className="turn">
          <div className="user-row">
            <div className="user-bubble">{job.question}</div>
          </div>
          <div className="report-card pending">
            <ProgressPanel
              snapshot={job.snapshot}
              startedAt={job.startedAt}
              onCancel={onCancel}
            />
          </div>
        </section>
      )}

      {activeChat && (
        <ResearchPlan
          chat={activeChat}
          job={job}
          busy={busy}
          onPlan={onPlan}
          onCancel={onCancel}
        />
      )}
    </div>
  );
}
