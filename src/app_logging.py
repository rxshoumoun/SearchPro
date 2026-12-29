"""Structured logging helpers for SearchPro.

Logs go to a rotating file (``searchpro.log``) by default.  Messages use
``event key=value`` pairs so they can be filtered with ``src/log_tools.py``
or the ``GET /api/logs`` endpoint.  Prompts, page contents, and API keys are
never written to the log.
"""

import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional

from langchain_core.messages import BaseMessage


logger = logging.getLogger("searchpro")

_CONTEXT: ContextVar[dict] = ContextVar("searchpro_log_context", default={})
_SECRET_PATTERN = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{10,})")


def log_file_path() -> Path:
    configured = os.getenv("SEARCHPRO_LOG_FILE")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[1] / "searchpro.log"


def redact_secrets(text: Any) -> str:
    """Remove API keys and collapse whitespace for safe log output."""
    safe_text = str(text)
    for env_name in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
        secret = os.getenv(env_name)
        if secret:
            safe_text = safe_text.replace(secret, "[redacted]")
    safe_text = _SECRET_PATTERN.sub("[redacted]", safe_text)
    return re.sub(r"\s+", " ", safe_text).strip()


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.2f}"
    text = redact_secrets(value).replace(" ", "_")
    if len(text) > 240:
        text = text[:237] + "..."
    return text or "none"


def log_event(event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Write one structured log line: ``event key=value ...``."""
    parts = [event]
    context = _CONTEXT.get()
    merged = {**context, **fields}
    for key in sorted(merged):
        value = merged[key]
        if value is None:
            continue
        parts.append(f"{key}={_format_value(value)}")
    logger.log(level, " ".join(parts))


@contextmanager
def bind_log_context(**fields: Any) -> Iterator[None]:
    """Add key/value fields to every ``log_event`` call in this block."""
    token = _CONTEXT.set({**_CONTEXT.get(), **fields})
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def log_exception(event: str, error: BaseException, **fields: Any) -> None:
    """Log an error with its type and a redacted message."""
    log_event(
        event,
        level=logging.ERROR,
        error_type=type(error).__name__,
        error=redact_secrets(error),
        **fields,
    )
    logger.debug("%s traceback", event, exc_info=error)


def configure_logging(
    log_file: Optional[Any] = None,
    level: Optional[Any] = None,
) -> logging.Logger:
    """Send app logs to a rotating file only. Keep the terminal clean."""
    level_name = str(level or os.getenv("SEARCHPRO_LOG_LEVEL", "INFO")).upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    logger.propagate = False

    # Silence third-party and root loggers so no log lines appear in the terminal.
    logging.basicConfig(level=logging.CRITICAL)
    root = logging.getLogger()
    root.setLevel(logging.CRITICAL)
    root.handlers = [logging.NullHandler()]
    for name in (
        "httpx",
        "httpcore",
        "urllib3",
        "trafilatura",
        "langchain",
        "langchain_core",
        "langchain_google_genai",
        "langchain_groq",
        "langchain_ollama",
        "ollama",
        "streamlit",
        "watchdog",
        "fastapi",
        "starlette",
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
        "multipart",
    ):
        third_party = logging.getLogger(name)
        third_party.setLevel(logging.CRITICAL)
        third_party.propagate = False
        third_party.addHandler(logging.NullHandler())

    if logger.handlers:
        return logger

    path = Path(log_file) if log_file else log_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        path,
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    logger.info("Performance logging initialized")
    return logger


def _payload_character_count(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, BaseMessage):
        return _payload_character_count(value.content)
    if isinstance(value, dict):
        return sum(_payload_character_count(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_payload_character_count(item) for item in value)
    return 0


def _ollama_metrics(response: Any) -> dict:
    metadata = getattr(response, "response_metadata", {}) or {}
    metric_names = (
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    )
    metrics = {}
    for name in metric_names:
        value = metadata.get(name)
        if isinstance(value, (int, float)):
            if name.endswith("_duration"):
                metrics[f"{name}_ms"] = round(value / 1_000_000, 2)
            else:
                metrics[name] = value
    return metrics


def invoke_with_timing(chain: Any, stage: str, inputs: dict) -> Any:
    """Invoke an LLM chain and log timing and size metrics without content."""
    started_at = perf_counter()
    input_characters = _payload_character_count(inputs)

    try:
        response = chain.invoke(inputs)
    except Exception as error:
        logger.warning(
            "llm_call_failed stage=%s duration_ms=%.2f input_chars=%d error_type=%s",
            stage,
            (perf_counter() - started_at) * 1000,
            input_characters,
            type(error).__name__,
        )
        raise

    output_characters = _payload_character_count(
        getattr(response, "content", "")
    )
    usage = getattr(response, "usage_metadata", {}) or {}
    logger.info(
        "llm_call_completed stage=%s duration_ms=%.2f input_chars=%d "
        "output_chars=%d input_tokens=%s output_tokens=%s ollama_metrics=%s",
        stage,
        (perf_counter() - started_at) * 1000,
        input_characters,
        output_characters,
        usage.get("input_tokens"),
        usage.get("output_tokens"),
        _ollama_metrics(response),
    )
    return response


def _chunk_text(chunk: Any) -> str:
    content = chunk if isinstance(chunk, str) else getattr(chunk, "content", "")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return content if isinstance(content, str) else ""


def stream_with_timing(
    chain: Any,
    stage: str,
    inputs: dict,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[Any] = None,
) -> Any:
    """Stream an LLM chain and report growing text. Falls back to invoke."""
    if on_chunk is None:
        return invoke_with_timing(chain, stage, inputs)

    started_at = perf_counter()
    input_characters = _payload_character_count(inputs)
    accumulated = ""
    last_chunk = None

    try:
        for chunk in chain.stream(inputs):
            if cancel_event is not None and cancel_event.is_set():
                break
            piece = _chunk_text(chunk)
            if piece:
                accumulated += piece
                last_chunk = chunk
                on_chunk(accumulated)
    except Exception as error:
        if not accumulated:
            logger.warning(
                "llm_stream_failed stage=%s duration_ms=%.2f input_chars=%d error_type=%s",
                stage,
                (perf_counter() - started_at) * 1000,
                input_characters,
                type(error).__name__,
            )
            raise

    text = accumulated.strip()
    usage = getattr(last_chunk, "usage_metadata", {}) or {}
    logger.info(
        "llm_call_completed stage=%s duration_ms=%.2f input_chars=%d "
        "output_chars=%d input_tokens=%s output_tokens=%s ollama_metrics=%s streamed=true",
        stage,
        (perf_counter() - started_at) * 1000,
        input_characters,
        len(text),
        usage.get("input_tokens"),
        usage.get("output_tokens"),
        _ollama_metrics(last_chunk),
    )
    return SimpleNamespace(text=text, content=text, usage_metadata=usage)
