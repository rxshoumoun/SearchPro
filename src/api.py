"""FastAPI backend for the SearchPro React UI."""

import logging
import os
import re
import uuid
from pathlib import Path
from time import perf_counter
from typing import Any, List, Literal, Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf.errors import PyPdfError

from app_logging import (
    bind_log_context,
    configure_logging,
    log_event,
    log_exception,
    logger,
)
from dotenv import load_dotenv

from database import Database
from log_tools import read_log_entries, summarize_entries
from pdf_export import build_chat_pdf
from pdf_utils import extract_pdf_text
from research_jobs import ResearchJobManager
from utils import format_to_plaintext

PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_VERSION = "2.0.0"
PROVIDER_API_KEY_ENV = {"google": "GOOGLE_API_KEY", "groq": "GROQ_API_KEY"}
MAX_UPLOAD_FILES = 10
MAX_PDF_BYTES = 25 * 1024 * 1024


def _default_database_path() -> str:
    configured = os.getenv("SEARCHPRO_DB_PATH")
    if configured:
        return configured
    return str(PROJECT_ROOT / "research_cache.db")


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    provider: Literal["ollama", "google", "groq"] = "ollama"
    model: Optional[str] = Field(default=None, max_length=200)
    base_url: Optional[str] = Field(default=None, max_length=500)
    api_key: Optional[str] = Field(default=None, max_length=500)
    chat_id: Optional[int] = None
    upload_ids: Optional[List[int]] = None


class PlanRequest(BaseModel):
    provider: Literal["ollama", "google", "groq"] = "ollama"
    model: Optional[str] = Field(default=None, max_length=200)
    base_url: Optional[str] = Field(default=None, max_length=500)
    api_key: Optional[str] = Field(default=None, max_length=500)


class RenameRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=200)


class ClientLogRequest(BaseModel):
    level: Literal["debug", "info", "warning", "error"] = "error"
    message: str = Field(..., min_length=1, max_length=2000)
    context: Optional[dict[str, Any]] = None


def _chat_summary(chat: dict) -> dict:
    last_turn = chat["messages"][-1] if chat.get("messages") else {}
    return {
        "id": chat["id"],
        "topic": chat["topic"],
        "created_at": chat["created_at"],
        "updated_at": chat["updated_at"],
        "date": chat["date"],
        "turn_count": chat["turn_count"],
        "last_question": last_turn.get("question", chat["topic"]),
        "has_plan": bool(chat.get("plan")),
    }


def _safe_file_name(topic: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", topic.strip()).strip("_")
    return cleaned[:60] or "report"


def create_app(
    database: Optional[Database] = None,
    job_manager: Optional[ResearchJobManager] = None,
    frontend_dist: Optional[Path] = None,
) -> FastAPI:
    load_dotenv()
    configure_logging()
    db = database or Database(_default_database_path())
    jobs = job_manager or ResearchJobManager(db)

    app = FastAPI(title="SearchPro API", version=API_VERSION)
    app.state.database = db
    app.state.jobs = jobs

    cors_origins = os.getenv(
        "SEARCHPRO_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in cors_origins if origin.strip()],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = uuid.uuid4().hex[:12]
        started_at = perf_counter()
        with bind_log_context(request_id=request_id):
            try:
                response = await call_next(request)
            except Exception as error:
                log_exception(
                    "api_request_failed",
                    error,
                    method=request.method,
                    path=request.url.path,
                    duration_ms=(perf_counter() - started_at) * 1000,
                )
                raise
            status_code = response.status_code
            if not request.url.path.startswith("/api") or status_code >= 400:
                log_event(
                    "api_request",
                    level=logging.WARNING if status_code >= 400 else logging.INFO,
                    method=request.method,
                    path=request.url.path,
                    status=status_code,
                    duration_ms=(perf_counter() - started_at) * 1000,
                )
            elif status_code < 400:
                log_event(
                    "api_request",
                    method=request.method,
                    path=request.url.path,
                    status=status_code,
                    duration_ms=(perf_counter() - started_at) * 1000,
                )
            response.headers["X-Request-ID"] = request_id
            return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, error: Exception):
        log_exception("api_unhandled_error", error, path=request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check the server logs."},
        )

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": API_VERSION}

    @app.post("/api/research", status_code=202)
    def start_research(body: ResearchRequest):
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question cannot be empty.")

        if body.provider in PROVIDER_API_KEY_ENV:
            env_name = PROVIDER_API_KEY_ENV[body.provider]
            if not (body.api_key or os.getenv(env_name)):
                raise HTTPException(
                    status_code=400,
                    detail=f"{body.provider.capitalize()} API key is required.",
                )

        if body.chat_id is not None and db.get_chat(body.chat_id) is None:
            raise HTTPException(status_code=404, detail="Chat not found.")

        job_id = jobs.submit(
            question,
            provider=body.provider,
            model=body.model,
            base_url=body.base_url,
            api_key=body.api_key,
            chat_id=body.chat_id,
            upload_ids=body.upload_ids,
        )
        log_event(
            "research_requested",
            job_id=job_id,
            provider=body.provider,
            model=body.model,
            chat_id=body.chat_id,
            follow_up=body.chat_id is not None,
            upload_count=len(body.upload_ids or []),
        )
        return {
            "job_id": job_id,
            "chat_id": body.chat_id,
            "status": "queued",
        }

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        snapshot = jobs.snapshot(job_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return snapshot

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        snapshot = jobs.cancel(job_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return snapshot

    @app.get("/api/chats")
    def list_chats(limit: int = Query(default=50, ge=1, le=200)):
        chats = db.get_chats(limit=limit)
        return {"chats": [_chat_summary(chat) for chat in chats]}

    @app.get("/api/chats/{chat_id}")
    def get_chat(chat_id: int):
        chat = db.get_chat(chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found.")
        return chat

    @app.post("/api/chats/{chat_id}/plan", status_code=202)
    def start_research_plan(chat_id: int, body: PlanRequest):
        if db.get_chat(chat_id) is None:
            raise HTTPException(status_code=404, detail="Chat not found.")
        if body.provider in PROVIDER_API_KEY_ENV:
            env_name = PROVIDER_API_KEY_ENV[body.provider]
            if not (body.api_key or os.getenv(env_name)):
                raise HTTPException(
                    status_code=400,
                    detail=f"{body.provider.capitalize()} API key is required.",
                )
        job_id = jobs.submit_plan(
            chat_id,
            provider=body.provider,
            model=body.model,
            base_url=body.base_url,
            api_key=body.api_key,
        )
        log_event(
            "plan_requested",
            job_id=job_id,
            chat_id=chat_id,
            provider=body.provider,
            model=body.model,
        )
        return {"job_id": job_id, "chat_id": chat_id, "status": "queued"}

    @app.patch("/api/chats/{chat_id}")
    def rename_chat(chat_id: int, body: RenameRequest):
        try:
            db.rename_report(chat_id, body.topic)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Chat not found.") from error
        log_event("chat_renamed", chat_id=chat_id)
        return {"id": chat_id, "topic": body.topic.strip()}

    @app.delete("/api/chats/{chat_id}")
    def delete_chat(chat_id: int):
        try:
            db.delete_report(chat_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Chat not found.") from error
        log_event("chat_deleted", chat_id=chat_id)
        return {"deleted": True, "id": chat_id}

    @app.get("/api/chats/{chat_id}/export")
    def export_chat(
        chat_id: int,
        format: str = Query(default="md", pattern="^(md|txt|pdf)$"),
        up_to: Optional[int] = Query(default=None, ge=1),
    ):
        chat = db.get_chat(chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found.")
        turns = chat.get("messages") or []
        file_base = _safe_file_name(chat["topic"])
        if format == "pdf":
            if not turns:
                raise HTTPException(status_code=422, detail="Chat has no reports to export.")
            if up_to is not None and up_to > len(turns):
                raise HTTPException(
                    status_code=422,
                    detail=f"up_to must be between 1 and {len(turns)}.",
                )
            selected = turns[:up_to] if up_to is not None else turns
            data = build_chat_pdf(chat, selected)
            log_event(
                "chat_exported",
                chat_id=chat_id,
                format="pdf",
                turns=len(selected),
                total_turns=len(turns),
            )
            return Response(
                data,
                media_type="application/pdf",
                headers={
                    "Content-Disposition": f'attachment; filename="{file_base}_report.pdf"'
                },
            )
        report = turns[-1]["report"] if turns else chat["report"]
        if format == "txt":
            text = format_to_plaintext(report)
            return PlainTextResponse(
                text,
                headers={
                    "Content-Disposition": f'attachment; filename="{file_base}_report.txt"'
                },
            )
        log_event("chat_exported", chat_id=chat_id, format=format, turns=1)
        return Response(
            report,
            media_type="text/markdown",
            headers={
                "Content-Disposition": f'attachment; filename="{file_base}_report.md"'
            },
        )

    @app.post("/api/uploads", status_code=201)
    async def upload_pdfs(
        files: List[UploadFile] = File(...),
        chat_id: Optional[int] = Form(default=None),
    ):
        if chat_id is not None and db.get_chat(chat_id) is None:
            raise HTTPException(status_code=404, detail="Chat not found.")
        if len(files) > MAX_UPLOAD_FILES:
            raise HTTPException(
                status_code=422,
                detail=f"You can upload at most {MAX_UPLOAD_FILES} PDFs at a time.",
            )
        stored = []
        errors = []
        for file in files:
            filename = file.filename or "document.pdf"
            data = await file.read()
            if not data:
                errors.append(f"{filename}: The file is empty.")
                continue
            if len(data) > MAX_PDF_BYTES:
                errors.append(f"{filename}: The file is larger than 25 MB.")
                continue
            try:
                text = extract_pdf_text(data)
            except (PyPdfError, ValueError) as error:
                log_event(
                    "pdf_upload_failed",
                    level=logging.WARNING,
                    error_type=type(error).__name__,
                )
                errors.append(
                    f"{filename}: Could not extract text from the PDF: {error}"
                )
                continue
            upload = db.add_upload(
                filename=filename,
                text=text,
                pdf_data=data,
                chat_id=chat_id,
            )
            upload["warning"] = (
                None
                if text
                else "No extractable text was found in this PDF. Scanned pages may require OCR."
            )
            stored.append(upload)
        if not stored and errors:
            raise HTTPException(status_code=422, detail=" ".join(errors))
        log_event(
            "pdf_uploads_stored",
            count=len(stored),
            failed=len(errors),
            chat_id=chat_id,
        )
        return {"uploads": stored, "errors": errors}

    @app.get("/api/uploads")
    def list_uploads(chat_id: Optional[int] = Query(default=None)):
        return {"uploads": db.get_uploads(chat_id)}

    @app.delete("/api/uploads/{upload_id}")
    def delete_upload(upload_id: int):
        if not db.delete_upload(upload_id):
            raise HTTPException(status_code=404, detail="Upload not found.")
        return {"deleted": True, "id": upload_id}

    @app.get("/api/uploads/{upload_id}/file")
    def get_upload_file(upload_id: int):
        upload = db.get_upload_file(upload_id)
        if upload is None or not upload["pdf_data"]:
            raise HTTPException(status_code=404, detail="Upload file not found.")
        safe_name = quote(upload["filename"] or "document.pdf")
        return Response(
            upload["pdf_data"],
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"inline; filename*=UTF-8''{safe_name}"
            },
        )

    @app.post("/api/pdf/extract")
    async def extract_pdf(file: UploadFile = File(...)):
        data = await file.read()
        if not data:
            raise HTTPException(status_code=422, detail="The uploaded file is empty.")
        try:
            text = extract_pdf_text(data)
        except (PyPdfError, ValueError) as error:
            log_event("pdf_extract_failed", level=logging.WARNING, error_type=type(error).__name__)
            raise HTTPException(
                status_code=422,
                detail=f"Could not extract text from the PDF: {error}",
            ) from error
        log_event("pdf_extracted", chars=len(text), filename=file.filename or "")
        return {
            "filename": file.filename or "document.pdf",
            "text": text,
            "char_count": len(text),
            "warning": (
                None
                if text
                else "No extractable text was found in this PDF. Scanned pages may require OCR."
            ),
        }

    @app.post("/api/logs")
    def write_client_log(body: ClientLogRequest):
        level_value = getattr(logging, body.level.upper(), logging.ERROR)
        context = {}
        for key, value in (body.context or {}).items():
            if isinstance(value, (str, int, float, bool)) and len(str(value)) < 200:
                context[str(key)[:40]] = value
        log_event("client_log", level=level_value, message=body.message[:500], **context)
        return {"ok": True}

    @app.get("/api/logs")
    def get_logs(
        limit: int = Query(default=100, ge=1, le=1000),
        level: Optional[str] = Query(default=None),
        event: Optional[str] = Query(default=None),
    ):
        entries = read_log_entries(limit=limit, level=level, event=event)
        return {
            "entries": entries,
            "summary": summarize_entries(entries),
            "log_file": str(logger.handlers[0].baseFilename) if logger.handlers else None,
        }

    dist = frontend_dist if frontend_dist is not None else PROJECT_ROOT / "frontend" / "dist"
    dist = Path(dist)
    if (dist / "index.html").is_file():
        assets_dir = dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/")
        def serve_index():
            return FileResponse(dist / "index.html")

        @app.get("/{full_path:path}")
        def serve_frontend(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found.")
            candidate = (dist / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and str(candidate).startswith(str(dist.resolve()))
            ):
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")
    else:

        @app.get("/")
        def api_only_root():
            return {
                "message": "SearchPro API is running. Build the UI with `npm run build` in frontend/.",
                "docs": "/docs",
            }

    log_event("api_started", version=API_VERSION, database=str(db.db_path))
    return app


def _server_port() -> int:
    for name in ("PORT", "SEARCHPRO_PORT"):
        raw = os.getenv(name, "").strip()
        if not raw:
            continue
        try:
            port = int(raw)
        except ValueError:
            continue
        if 1 <= port <= 65535:
            return port
    return 8000


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:create_app",
        factory=True,
        host=os.getenv("SEARCHPRO_HOST", "127.0.0.1"),
        port=_server_port(),
        log_level="warning",
    )
