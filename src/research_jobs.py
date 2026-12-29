"""Background research job orchestration for the API.

Wraps the FIFO job queue, tracks job snapshots for polling, logs every job
lifecycle event, and stores results as one chat entry with turns.
"""

import threading
import time
import uuid
from threading import Event, Lock
from time import perf_counter
from typing import Optional

from agents import APITokenLimitError, generate_research_plan, run_research_team
from app_logging import bind_log_context, log_event, log_exception, redact_secrets
from database import Database
from job_queue import get_job_queue
from search_utils import build_upload_source
from research_service import (
    append_follow_up,
    build_chat_sources,
    build_history_text,
    get_or_run_research,
)


STAGE_LABELS = {
    "researcher": "Researcher",
    "analyst": "Analyst",
    "writer": "Writer",
    "planner": "Planner",
}
MAX_STORED_JOBS = 100
MAX_PARTIAL_OUTPUT_CHARS = 20000


def run_research_job(
    job: dict,
    database: Database,
    question: str,
    provider: str,
    model: Optional[str],
    base_url: Optional[str],
    api_key: Optional[str],
    chat_id: Optional[int],
    upload_ids: Optional[list] = None,
) -> None:
    cancel_event = job["cancel_event"]
    started_at = perf_counter()

    with bind_log_context(job_id=job["id"], chat_id=chat_id):
        log_event(
            "research_job_started",
            provider=provider,
            model=model,
            follow_up=chat_id is not None,
            upload_count=len(upload_ids or []),
        )
        used_upload_ids = []
        job.setdefault("warnings", [])

        def add_warning(warning: dict) -> None:
            if not isinstance(warning, dict) or not warning.get("message"):
                return
            with job["lock"]:
                existing = job.setdefault("warnings", [])
                if any(item.get("code") == warning.get("code") for item in existing):
                    return
                existing.append(
                    {
                        "code": warning.get("code", "warning"),
                        "reason": warning.get("reason", ""),
                        "message": warning["message"],
                    }
                )

        def resolve_upload_sources(chat=None):
            uploads = []
            seen_ids = set()
            if chat is not None:
                for upload in database.get_uploads_with_text(chat_id=chat["id"]):
                    if upload["id"] not in seen_ids:
                        uploads.append(upload)
                        seen_ids.add(upload["id"])
            if upload_ids:
                for upload in database.get_uploads_with_text(upload_ids=upload_ids):
                    if upload["id"] not in seen_ids:
                        uploads.append(upload)
                        seen_ids.add(upload["id"])
            elif chat is None:
                for upload in database.get_uploads_with_text(chat_id=None):
                    if upload["id"] not in seen_ids:
                        uploads.append(upload)
                        seen_ids.add(upload["id"])
            sources = []
            for upload in uploads:
                if not str(upload.get("text") or "").strip():
                    continue
                sources.append(build_upload_source(upload))
                if upload["id"] not in used_upload_ids:
                    used_upload_ids.append(upload["id"])
            return sources

        def update_live_progress(stage, progress, message, partial=None):
            if cancel_event.is_set():
                return
            with job["lock"]:
                job["current_agent"] = stage
                job["progress"] = progress
                job["status_message"] = message
                if partial is not None and stage == "writer":
                    job["partial_output"] = partial[-MAX_PARTIAL_OUTPUT_CHARS:]

        def update_progress(state):
            if cancel_event.is_set():
                return
            current_agent = state.get("current_agent", "")
            progress_by_agent = {
                "researcher": (1 / 3, "Research stage complete. Analyzing findings..."),
                "analyst": (2 / 3, "Analysis complete. Writing the report..."),
                "writer": (0.95, "Report written. Finalizing..."),
            }
            stage_progress = progress_by_agent.get(current_agent)
            if not stage_progress:
                return
            progress, message = stage_progress
            log_event(
                "research_stage_completed",
                stage=current_agent,
                elapsed_ms=(perf_counter() - started_at) * 1000,
            )
            with job["lock"]:
                job["progress"] = progress
                job["status_message"] = message
                job["current_agent"] = current_agent

        def workflow(chat=None):
            with job["lock"]:
                job["progress"] = max(job.get("progress", 0.0), 0.05)
                job["status_message"] = (
                    "Researching your follow-up question..."
                    if chat is not None
                    else "Searching the web and gathering research..."
                )
            history = build_history_text(chat["messages"]) if chat else None
            chat_topic = chat["topic"] if chat else None
            upload_sources = resolve_upload_sources(chat)
            log_event(
                "research_workflow_started",
                provider=provider,
                model=model,
                follow_up=chat is not None,
                history_chars=len(history or ""),
                upload_count=len(upload_sources),
            )
            return run_research_team(
                question,
                callback=update_progress,
                cancel_event=cancel_event,
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                on_progress=update_live_progress,
                history=history,
                chat_topic=chat_topic,
                uploads=upload_sources,
                on_warning=add_warning,
            )

        def finish_completed(result: dict, message: str):
            with job["lock"]:
                job["result"] = result
                job["cached"] = bool(result.get("cached"))
                job["chat_id"] = result["chat"]["id"]
                job["progress"] = 1.0
                job["status_message"] = message
                job["partial_output"] = ""
            log_event(
                "research_result_ready",
                cached=bool(result.get("cached")),
                chat_id=result["chat"]["id"],
                follow_up=chat_id is not None,
            )

        def finish_cancelled(message: str):
            with job["lock"]:
                job["cancelled"] = True
                job["status_message"] = message
            log_event("research_job_cancelled", stage=job.get("current_agent", ""))

        try:
            namespace = f"{provider}:{model or ''}"
            if chat_id is None:
                cache_upload_ids = list(upload_ids or [])
                if not cache_upload_ids:
                    cache_upload_ids = [
                        upload["id"]
                        for upload in database.get_uploads_with_text(chat_id=None)
                    ]
                if cache_upload_ids:
                    namespace += ":uploads:" + ",".join(
                        str(value) for value in sorted(set(cache_upload_ids))
                    )
                entry = get_or_run_research(
                    question,
                    database,
                    workflow,
                    cache_namespace=namespace,
                )
                if cancel_event.is_set():
                    finish_cancelled("Search stopped.")
                elif entry is not None:
                    cached_flag = bool(entry.get("cached"))
                    chat = {key: value for key, value in entry.items() if key != "cached"}
                    if not cached_flag and used_upload_ids:
                        database.attach_uploads(used_upload_ids, chat["id"])
                    finish_completed(
                        {
                            "chat": chat,
                            "turn": chat["messages"][-1],
                            "cached": cached_flag,
                        },
                        "Loaded a saved report for this topic."
                        if cached_flag
                        else "Research complete.",
                    )
                else:
                    with job["lock"]:
                        job["error"] = "Research workflow ended without producing a report."
            else:
                follow_up_result = append_follow_up(
                    chat_id,
                    question,
                    database,
                    workflow,
                )
                if cancel_event.is_set():
                    finish_cancelled("Search stopped.")
                elif follow_up_result is not None:
                    if used_upload_ids:
                        database.attach_uploads(
                            used_upload_ids,
                            follow_up_result["chat"]["id"],
                        )
                    finish_completed(follow_up_result, "Follow-up complete.")
                else:
                    with job["lock"]:
                        job["error"] = "Research workflow ended without producing a report."
        except APITokenLimitError as error:
            with job["lock"]:
                job["quota_exhausted"] = True
                job["status_message"] = str(error)
            log_event(
                "research_job_quota_exhausted",
                level=30,
                provider=provider,
                model=model,
            )
        except Exception as error:
            log_exception(
                "research_job_failed",
                error,
                provider=provider,
                model=model,
                follow_up=chat_id is not None,
            )
            with job["lock"]:
                job["error"] = redact_secrets(error)
        finally:
            with job["lock"]:
                status = (
                    "cancelled"
                    if job.get("cancelled")
                    else "failed"
                    if job.get("error")
                    else "completed"
                )
            log_event(
                "research_job_finished",
                provider=provider,
                model=model,
                status=status,
                duration_ms=(perf_counter() - started_at) * 1000,
            )


def run_plan_job(
    job: dict,
    database: Database,
    chat_id: int,
    provider: str,
    model: Optional[str],
    base_url: Optional[str],
    api_key: Optional[str],
) -> None:
    """Create and store a guidance-only research plan for an existing chat."""
    cancel_event = job["cancel_event"]
    started_at = perf_counter()

    with bind_log_context(job_id=job["id"], chat_id=chat_id):
        log_event("plan_job_started", provider=provider, model=model)

        def update_live_progress(stage, progress, message, partial=None):
            if cancel_event.is_set():
                return
            with job["lock"]:
                job["current_agent"] = stage
                job["progress"] = progress
                job["status_message"] = message
                if partial is not None:
                    job["partial_output"] = partial[-MAX_PARTIAL_OUTPUT_CHARS:]

        def finish_cancelled(message: str):
            with job["lock"]:
                job["cancelled"] = True
                job["status_message"] = message
            log_event("plan_job_cancelled")

        try:
            with job["lock"]:
                job["progress"] = max(job.get("progress", 0.0), 0.05)
                job["status_message"] = "Preparing your research plan..."
            chat = database.get_chat(chat_id)
            if chat is None:
                raise KeyError(f"Report {chat_id} does not exist.")
            sources = build_chat_sources(chat)
            existing_urls = {source["url"] for source in sources}
            uploaded_sources = [
                build_upload_source(upload)
                for upload in database.get_uploads_with_text(chat_id=chat_id)
                if str(upload.get("text") or "").strip()
            ]
            sources = [
                {"title": source["title"], "url": source["url"]}
                for source in uploaded_sources
                if source["url"] not in existing_urls
            ] + sources
            history = build_history_text(chat["messages"])
            log_event(
                "research_plan_started",
                provider=provider,
                model=model,
                source_count=len(sources),
                history_chars=len(history),
            )
            result = generate_research_plan(
                topic=chat["topic"],
                history=history,
                sources=sources,
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                on_progress=update_live_progress,
                cancel_event=cancel_event,
            )
            if cancel_event.is_set():
                finish_cancelled("Plan stopped.")
                return
            content = (result or {}).get("content") or ""
            if not content.strip():
                with job["lock"]:
                    job["error"] = "Research plan ended without any content."
                return
            updated_chat = database.save_research_plan(
                chat_id,
                content,
                (result or {}).get("citations") or [],
            )
            with job["lock"]:
                job["result"] = {
                    "chat": updated_chat,
                    "plan": updated_chat.get("plan"),
                }
                job["progress"] = 1.0
                job["status_message"] = "Research plan ready."
                job["partial_output"] = ""
            log_event("research_plan_ready", chat_id=chat_id)
        except APITokenLimitError as error:
            with job["lock"]:
                job["quota_exhausted"] = True
                job["status_message"] = str(error)
            log_event(
                "plan_job_quota_exhausted",
                level=30,
                provider=provider,
                model=model,
            )
        except Exception as error:
            log_exception(
                "plan_job_failed",
                error,
                provider=provider,
                model=model,
            )
            with job["lock"]:
                job["error"] = redact_secrets(error)
        finally:
            with job["lock"]:
                status = (
                    "cancelled"
                    if job.get("cancelled")
                    else "failed"
                    if job.get("error")
                    else "completed"
                )
            log_event(
                "plan_job_finished",
                provider=provider,
                model=model,
                status=status,
                duration_ms=(perf_counter() - started_at) * 1000,
            )


class ResearchJobManager:
    """Keeps job snapshots for polling and prunes old finished jobs."""

    def __init__(
        self,
        database: Database,
        job_queue=None,
        max_stored_jobs: int = MAX_STORED_JOBS,
    ):
        self._database = database
        self._queue = job_queue or get_job_queue()
        self._jobs = {}
        self._lock = threading.Lock()
        self._max_stored_jobs = max_stored_jobs

    def submit(
        self,
        question: str,
        provider: str = "ollama",
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        chat_id: Optional[int] = None,
        upload_ids: Optional[list] = None,
    ) -> str:
        job = {
            "id": uuid.uuid4().hex,
            "kind": "research",
            "cancel_event": Event(),
            "lock": Lock(),
            "progress": 0.0,
            "current_agent": "",
            "status_message": "Starting research...",
            "question": question,
            "chat_id": chat_id,
            "provider": provider,
            "model": model,
            "warnings": [],
            "done": False,
            "created_at": time.time(),
        }
        with self._lock:
            self._jobs[job["id"]] = job
            self._prune_locked()
        self._queue.submit(
            job,
            run_research_job,
            self._database,
            question,
            provider,
            model,
            base_url,
            api_key,
            chat_id,
            upload_ids or [],
        )
        return job["id"]

    def submit_plan(
        self,
        chat_id: int,
        provider: str = "ollama",
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> str:
        """Queue a guidance-only research plan job for an existing chat."""
        job = {
            "id": uuid.uuid4().hex,
            "kind": "plan",
            "cancel_event": Event(),
            "lock": Lock(),
            "progress": 0.0,
            "current_agent": "",
            "status_message": "Preparing your research plan...",
            "question": None,
            "chat_id": chat_id,
            "provider": provider,
            "model": model,
            "done": False,
            "created_at": time.time(),
        }
        with self._lock:
            self._jobs[job["id"]] = job
            self._prune_locked()
        self._queue.submit(
            job,
            run_plan_job,
            self._database,
            chat_id,
            provider,
            model,
            base_url,
            api_key,
        )
        return job["id"]

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self._max_stored_jobs:
            return
        finished = sorted(
            (item for item in self._jobs.values() if item.get("done")),
            key=lambda item: item.get("created_at", 0),
        )
        for item in finished:
            if len(self._jobs) <= self._max_stored_jobs:
                break
            self._jobs.pop(item["id"], None)

    def snapshot(self, job_id: str) -> Optional[dict]:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        with job["lock"]:
            current_agent = job.get("current_agent", "")
            return {
                "job_id": job_id,
                "kind": job.get("kind", "research"),
                "status": job.get("status", "queued"),
                "done": bool(job.get("done")),
                "progress": round(float(job.get("progress", 0.0)), 3),
                "current_agent": current_agent,
                "stage": STAGE_LABELS.get(current_agent, ""),
                "message": job.get("status_message", ""),
                "queue_position": job.get("queue_position", 0),
                "cancelled": bool(job.get("cancelled")),
                "cancel_requested": job["cancel_event"].is_set(),
                "error": job.get("error"),
                "warnings": list(job.get("warnings", [])),
                "quota_exhausted": bool(job.get("quota_exhausted")),
                "cached": bool(job.get("cached")),
                "chat_id": job.get("chat_id"),
                "question": job.get("question"),
                "partial_output": (
                    job.get("partial_output", "")
                    if current_agent == "writer" or job.get("kind") == "plan"
                    else ""
                ),
                "result": job.get("result"),
                "created_at": job.get("created_at"),
                "started_at": job.get("started_at"),
                "finished_at": job.get("finished_at"),
            }

    def cancel(self, job_id: str) -> Optional[dict]:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        job["cancel_event"].set()
        with job["lock"]:
            if not job.get("done"):
                job["status_message"] = (
                    "Stop requested. Waiting for the current model request to finish..."
                )
        log_event("research_cancel_requested", job_id=job_id)
        return self.snapshot(job_id)
