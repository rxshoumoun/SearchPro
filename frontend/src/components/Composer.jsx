import { useEffect, useRef, useState } from "react";
import { ArrowUp } from "./Icons.jsx";

export default function Composer({ disabled, followUp, onSubmit }) {
  const [value, setValue] = useState("");
  const textareaRef = useRef(null);

  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
  }, [value]);

  const submit = () => {
    const question = value.trim();
    if (!question || disabled) return;
    setValue("");
    onSubmit(question);
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <div className="composer">
      <div className={`composer-box ${disabled ? "disabled" : ""}`}>
        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          disabled={disabled}
          placeholder={followUp ? "Ask a follow-up in this chat..." : "Ask SearchPro to research a topic..."}
          aria-label="Research question"
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={handleKeyDown}
        />
        <button
          type="button"
          className="send-button"
          onClick={submit}
          disabled={disabled || !value.trim()}
          aria-label="Send question"
          title="Send question"
        >
          <ArrowUp size={18} />
        </button>
      </div>
      <p className="composer-hint">
        {followUp ? (
          "Follow-ups stay in this chat and use the earlier turns as context."
        ) : (
          <>
            Press <kbd>Enter</kbd> to send · <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line
          </>
        )}
      </p>
    </div>
  );
}
