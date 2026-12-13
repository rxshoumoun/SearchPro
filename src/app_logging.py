import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.messages import BaseMessage


logger = logging.getLogger("searchpro")


def configure_logging() -> logging.Logger:
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger

    log_path = Path(__file__).resolve().parents[1] / "searchpro.log"
    handler = RotatingFileHandler(
        log_path,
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