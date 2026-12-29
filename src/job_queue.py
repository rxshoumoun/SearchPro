"""Background research queue with one FIFO worker thread.

Research jobs are submitted to the queue and run one at a time by a
daemon worker.  This keeps local Ollama memory use stable (one model
load) and lets the API show queue position and progress.
"""

import queue
import threading
import time
import uuid
from time import perf_counter

from app_logging import bind_log_context, log_event, log_exception, redact_secrets


class ResearchJobQueue:
    """FIFO job queue backed by a single daemon worker thread."""

    def __init__(self):
        self._queue = queue.Queue()
        self._jobs = {}
        self._lock = threading.Lock()
        self._worker = None

    def submit(self, job, runner, *args, **kwargs):
        """Queue a job and start the worker if it is not running."""
        with self._lock:
            job["id"] = job.get("id") or uuid.uuid4().hex
            job["status"] = "queued"
            job["done"] = False
            job["queued_at"] = time.time()
            self._jobs[job["id"]] = job
            job["queue_position"] = self._queued_count_locked()
            self._ensure_worker_locked()
        log_event("job_queued", job_id=job["id"], queue_position=job["queue_position"])
        self._queue.put((job["id"], runner, args, kwargs))
        return job

    def queue_length(self) -> int:
        return self._queue.qsize()

    def _ensure_worker_locked(self):
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._run,
                name="research-worker",
                daemon=True,
            )
            self._worker.start()

    def _queued_count_locked(self) -> int:
        return sum(
            1 for item in self._jobs.values() if item.get("status") == "queued"
        )

    def _run(self):
        while True:
            job_id, runner, args, kwargs = self._queue.get()
            with self._lock:
                job = self._jobs.get(job_id)
            if job is None:
                self._queue.task_done()
                continue

            job["queue_position"] = 0
            job["status"] = "running"
            job["started_at"] = time.time()
            started_at = perf_counter()
            with bind_log_context(job_id=job_id):
                log_event("job_started")
                try:
                    if job["cancel_event"].is_set():
                        job["cancelled"] = True
                    else:
                        runner(job, *args, **kwargs)
                except Exception as error:  # pragma: no cover - defensive guard
                    job["error"] = redact_secrets(error)
                    log_exception("job_unhandled_error", error)
                finally:
                    job["status"] = "completed"
                    job["done"] = True
                    job["finished_at"] = time.time()
                    log_event(
                        "job_finished",
                        status="cancelled" if job.get("cancelled") else ("error" if job.get("error") else "completed"),
                        duration_ms=(perf_counter() - started_at) * 1000,
                    )
                    with self._lock:
                        self._jobs.pop(job_id, None)
                    self._queue.task_done()


_job_queue = ResearchJobQueue()


def get_job_queue() -> ResearchJobQueue:
    return _job_queue
