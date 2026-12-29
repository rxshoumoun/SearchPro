from typing import Callable, Optional

from database import Database
from search_utils import remove_sources_section


MAX_HISTORY_TURNS = 3
MAX_HISTORY_REPORT_CHARS = 1200


def is_error_report(report: str) -> bool:
    return report.lstrip().startswith("Error generating report:")


def _result_citations(result: dict) -> list:
    """Read citation metadata from the top level or the graph findings."""
    citations = result.get("citations")
    if not citations:
        findings = result.get("findings") or {}
        citations = findings.get("citations") or []
    return citations


def build_history_text(turns: list) -> str:
    """Build a compact context summary of earlier turns in the same chat."""
    recent_turns = turns[-MAX_HISTORY_TURNS:]
    parts = []
    for turn in recent_turns:
        question = str(turn.get("question", "")).strip()
        report = remove_sources_section(str(turn.get("report", "")))
        if len(report) > MAX_HISTORY_REPORT_CHARS:
            report = report[:MAX_HISTORY_REPORT_CHARS].rstrip() + " ..."
        parts.append(f"User question: {question}\nAssistant answer excerpt: {report}")
    return "\n\n".join(parts)


def build_chat_sources(chat: dict) -> list:
    """Collect unique sources cited across all turns of a chat, in order."""
    sources = []
    seen = set()
    for turn in chat.get("messages") or []:
        for citation in turn.get("citations") or []:
            url = str(citation.get("url", "")).strip()
            if not url or url in seen:
                continue
            seen.add(url)
            sources.append(
                {
                    "title": str(citation.get("title", "")).strip(),
                    "url": url,
                }
            )
    return sources


def get_or_run_research(
    topic: str,
    database: Database,
    run_workflow: Callable[[], Optional[dict]],
    cache_namespace: Optional[str] = None,
) -> Optional[dict]:
    """Return a cached chat for this topic, or run the workflow and save one."""
    cached_report = database.get_cached_report(topic, cache_namespace)
    if cached_report is not None:
        if is_error_report(cached_report["report"]):
            database.delete_cached_report(
                topic,
                cached_report["report"],
                cache_namespace,
            )
        else:
            return {
                **cached_report,
                "topic": cached_report["topic"],
                "cached": True,
            }

    result = run_workflow()
    if not result or result.get("cancelled") or not result.get("final_report"):
        return None

    report = result["final_report"]
    if is_error_report(report):
        return None

    citations = _result_citations(result)
    report_id = database.cache_research(
        topic,
        report,
        cache_namespace,
        citations=citations,
        question=topic,
    )
    entry = database.get_chat(report_id)
    return {**entry, "cached": False}


def append_follow_up(
    chat_id: int,
    question: str,
    database: Database,
    run_workflow: Callable[[dict], Optional[dict]],
) -> Optional[dict]:
    """Run a follow-up question and add it as a turn in the same chat row."""
    chat = database.get_chat(chat_id)
    if chat is None:
        raise KeyError(f"Report {chat_id} does not exist.")

    result = run_workflow(chat)
    if not result or result.get("cancelled") or not result.get("final_report"):
        return None

    report = result["final_report"]
    if is_error_report(report):
        return None

    citations = _result_citations(result)
    updated_chat = database.append_turn(chat_id, question, report, citations)
    return {
        "chat": updated_chat,
        "turn": updated_chat["messages"][-1],
        "cached": False,
    }
