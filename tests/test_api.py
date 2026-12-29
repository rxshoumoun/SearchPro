import os
import sys
import tempfile
import time
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

_TEMP_ROOT = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ.setdefault("SEARCHPRO_LOG_FILE", str(Path(_TEMP_ROOT.name) / "test.log"))
os.environ.setdefault("SEARCHPRO_DB_PATH", str(Path(_TEMP_ROOT.name) / "import.db"))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient
from pypdf import PdfReader

from agents import APITokenLimitError
from api import create_app
from database import Database
from search_utils import refine_citations

SAMPLE_SOURCES = [
    {"title": "Source One", "url": "https://example.com/one", "snippet": "First source text."},
    {"title": "Source Two", "url": "https://example.com/two", "snippet": "Second source text."},
]
SAMPLE_PDF = (
    Path(__file__).resolve().parents[1] / "Documents" / "effectuation-3-pager.pdf"
)


def _fake_research(topic, **kwargs):
    on_progress = kwargs.get("on_progress")
    callback = kwargs.get("callback")
    if on_progress:
        on_progress("researcher", 0.1, "Searching the web...")
        on_progress("writer", 0.7, "Writer is drafting the report...", "Partial text")
    report, citations = refine_citations(
        f"## {topic}\n\nFinding from evidence [1] and a bad reference [9].",
        SAMPLE_SOURCES,
    )
    state = {
        "messages": [],
        "research_topic": topic,
        "chat_topic": kwargs.get("chat_topic") or "",
        "history": kwargs.get("history") or "",
        "current_agent": "researcher",
        "findings": {"citations": citations},
        "final_report": report,
        "cancelled": False,
    }
    if callback:
        callback(state)
    state["current_agent"] = "writer"
    return state


class ApiTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(str(Path(self.temp_dir.name) / "cache.db"))
        self.app = create_app(
            database=self.database,
            frontend_dist=Path(self.temp_dir.name) / "no-dist",
        )
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self.temp_dir.cleanup()

    def _wait_for_job(self, job_id, timeout=8.0):
        deadline = time.time() + timeout
        snapshot = None
        while time.time() < deadline:
            response = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(response.status_code, 200)
            snapshot = response.json()
            if snapshot["done"]:
                return snapshot
            time.sleep(0.02)
        self.fail(f"Job did not finish in time: {snapshot}")

    def _start_job(self, question, **extra):
        payload = {"question": question, "provider": "ollama", "model": "qwen3.5:4b"}
        payload.update(extra)
        response = self.client.post("/api/research", json=payload)
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["job_id"]

    def _database_row_count(self):
        with self.database._connection() as connection:
            return connection.execute(
                "SELECT COUNT(*) FROM research_cache"
            ).fetchone()[0]


class HealthAndValidationTests(ApiTestCase):
    def test_health_reports_ok(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_empty_question_is_rejected(self):
        response = self.client.post("/api/research", json={"question": "   "})
        self.assertEqual(response.status_code, 422)

    def test_invalid_provider_is_rejected(self):
        response = self.client.post(
            "/api/research",
            json={"question": "Solar power", "provider": "unknown"},
        )
        self.assertEqual(response.status_code, 422)

    def test_cloud_provider_requires_api_key(self):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}):
            response = self.client.post(
                "/api/research",
                json={"question": "Solar power", "provider": "google"},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("API key", response.json()["detail"])

    def test_follow_up_unknown_chat_returns_404(self):
        response = self.client.post(
            "/api/research",
            json={"question": "More details", "provider": "ollama", "chat_id": 999},
        )
        self.assertEqual(response.status_code, 404)

    def test_unknown_job_and_chat_return_404(self):
        self.assertEqual(self.client.get("/api/jobs/missing").status_code, 404)
        self.assertEqual(
            self.client.post("/api/jobs/missing/cancel").status_code, 404
        )
        self.assertEqual(self.client.get("/api/chats/999").status_code, 404)
        self.assertEqual(self.client.delete("/api/chats/999").status_code, 404)
        self.assertEqual(
            self.client.patch("/api/chats/999", json={"topic": "Name"}).status_code,
            404,
        )


class ResearchFlowTests(ApiTestCase):
    @patch("research_jobs.run_research_team", side_effect=_fake_research)
    def test_research_creates_chat_entry_with_valid_citations(self, _run):
        job_id = self._start_job("Solar power")
        snapshot = self._wait_for_job(job_id)

        self.assertFalse(snapshot["cancelled"])
        self.assertIsNone(snapshot["error"])
        chat = snapshot["result"]["chat"]
        turn = snapshot["result"]["turn"]
        self.assertFalse(snapshot["result"]["cached"])
        self.assertEqual(chat["topic"], "Solar power")
        self.assertEqual(chat["turn_count"], 1)
        self.assertEqual(turn["question"], "Solar power")
        self.assertIn("[1]", turn["report"])
        self.assertNotIn("[9]", turn["report"])
        self.assertEqual(len(turn["citations"]), 1)
        self.assertEqual(turn["citations"][0]["url"], "https://example.com/one")
        self.assertTrue(turn["citations"][0]["cited"])

        chats = self.client.get("/api/chats").json()["chats"]
        self.assertEqual(len(chats), 1)
        self.assertEqual(chats[0]["id"], chat["id"])
        self.assertEqual(chats[0]["turn_count"], 1)

        detail = self.client.get(f"/api/chats/{chat['id']}").json()
        self.assertEqual(len(detail["messages"]), 1)
        self.assertEqual(detail["citations"][0]["url"], "https://example.com/one")

    @patch("research_jobs.run_research_team")
    def test_follow_up_stays_in_same_chat_and_single_database_row(self, run):
        captured = []

        def recording_research(topic, **kwargs):
            captured.append({"topic": topic, **kwargs})
            return _fake_research(topic, **kwargs)

        run.side_effect = recording_research

        first_job = self._start_job("Solar power")
        first_snapshot = self._wait_for_job(first_job)
        chat_id = first_snapshot["result"]["chat"]["id"]

        follow_up_job = self._start_job("What are the main costs?", chat_id=chat_id)
        follow_up_snapshot = self._wait_for_job(follow_up_job)

        self.assertIsNone(follow_up_snapshot["error"])
        chat = follow_up_snapshot["result"]["chat"]
        self.assertEqual(chat["id"], chat_id)
        self.assertEqual(chat["turn_count"], 2)
        self.assertEqual(len(chat["messages"]), 2)
        self.assertEqual(chat["messages"][0]["question"], "Solar power")
        self.assertEqual(chat["messages"][1]["question"], "What are the main costs?")
        self.assertEqual(self._database_row_count(), 1)

        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[1]["topic"], "What are the main costs?")
        self.assertEqual(captured[1]["chat_topic"], "Solar power")
        self.assertIn("Solar power", captured[1]["history"])
        self.assertIn("Finding from evidence", captured[1]["history"])

        chats = self.client.get("/api/chats").json()["chats"]
        self.assertEqual(len(chats), 1)
        self.assertEqual(chats[0]["turn_count"], 2)

    @patch("research_jobs.run_research_team", side_effect=_fake_research)
    def test_same_topic_reuses_cached_chat_without_extra_row(self, run):
        first_job = self._start_job("Solar power")
        first = self._wait_for_job(first_job)

        second_job = self._start_job("  solar   POWER ")
        second = self._wait_for_job(second_job)

        self.assertTrue(second["cached"])
        self.assertTrue(second["result"]["cached"])
        self.assertEqual(second["result"]["chat"]["id"], first["result"]["chat"]["id"])
        self.assertEqual(self._database_row_count(), 1)
        self.assertEqual(run.call_count, 1)

    def test_cancel_stops_running_job_without_saving_chat(self):
        def slow_research(topic, **kwargs):
            cancel_event = kwargs.get("cancel_event")
            started = time.time()
            while cancel_event and not cancel_event.is_set() and time.time() - started < 5:
                time.sleep(0.01)
            return {"cancelled": True, "final_report": ""}

        with patch("research_jobs.run_research_team", side_effect=slow_research):
            job_id = self._start_job("Solar power")
            deadline = time.time() + 5
            while time.time() < deadline:
                snapshot = self.client.get(f"/api/jobs/{job_id}").json()
                if snapshot["status"] == "running":
                    break
                time.sleep(0.02)

            cancel_response = self.client.post(f"/api/jobs/{job_id}/cancel")
            self.assertEqual(cancel_response.status_code, 200)
            self.assertTrue(cancel_response.json()["cancel_requested"])

            snapshot = self._wait_for_job(job_id)
            self.assertTrue(snapshot["cancelled"])
            self.assertIsNone(snapshot["result"])
            self.assertEqual(self._database_row_count(), 0)

    def test_quota_error_is_reported_without_report(self):
        with patch(
            "research_jobs.run_research_team",
            side_effect=APITokenLimitError("quota reached"),
        ):
            job_id = self._start_job("Solar power")
            snapshot = self._wait_for_job(job_id)

        self.assertTrue(snapshot["quota_exhausted"])
        self.assertIsNone(snapshot["error"])
        self.assertEqual(self._database_row_count(), 0)

    def test_workflow_error_is_reported(self):
        with patch(
            "research_jobs.run_research_team",
            side_effect=RuntimeError("writer prompt failure"),
        ):
            job_id = self._start_job("Solar power")
            snapshot = self._wait_for_job(job_id)

        self.assertEqual(snapshot["error"], "writer prompt failure")
        self.assertIsNone(snapshot["result"])
        self.assertEqual(self._database_row_count(), 0)


def _fake_plan(topic, **kwargs):
    content, citations = refine_citations(
        "## Problem Statement\n\nGuidance from evidence [1] and a bad reference [9].",
        kwargs.get("sources") or SAMPLE_SOURCES,
    )
    return {"content": content, "citations": citations}


class ResearchPlanTests(ApiTestCase):
    @patch("research_jobs.run_research_team", side_effect=_fake_research)
    def test_plan_is_saved_on_same_chat_with_valid_citations(self, _run):
        job_id = self._start_job("Solar power")
        chat_id = self._wait_for_job(job_id)["result"]["chat"]["id"]

        with patch("research_jobs.generate_research_plan", side_effect=_fake_plan) as plan_call:
            response = self.client.post(
                f"/api/chats/{chat_id}/plan",
                json={"provider": "ollama", "model": "qwen3.5:4b"},
            )
            self.assertEqual(response.status_code, 202, response.text)
            snapshot = self._wait_for_job(response.json()["job_id"])

            self.assertEqual(snapshot["kind"], "plan")
            self.assertIsNone(snapshot["error"])
            plan = snapshot["result"]["chat"]["plan"]
            self.assertIn("[1]", plan["content"])
            self.assertNotIn("[9]", plan["content"])
            self.assertIn("## Sources", plan["content"])
            self.assertEqual(len(plan["citations"]), 1)
            self.assertTrue(plan["citations"][0]["cited"])

            detail = self.client.get(f"/api/chats/{chat_id}").json()
            self.assertEqual(detail["plan"]["content"], plan["content"])
            self.assertEqual(self._database_row_count(), 1)
            chats = self.client.get("/api/chats").json()["chats"]
            self.assertTrue(chats[0]["has_plan"])

            call_kwargs = plan_call.call_args.kwargs
            self.assertEqual(len(call_kwargs["sources"]), 1)
            self.assertEqual(call_kwargs["sources"][0]["url"], "https://example.com/one")
            self.assertIn("Solar power", call_kwargs["history"])
            self.assertEqual(call_kwargs["topic"], "Solar power")

    @patch("research_jobs.run_research_team", side_effect=_fake_research)
    def test_plan_validation_rules(self, _run):
        missing = self.client.post("/api/chats/999/plan", json={"provider": "ollama"})
        self.assertEqual(missing.status_code, 404)

        job_id = self._start_job("Solar power")
        chat_id = self._wait_for_job(job_id)["result"]["chat"]["id"]
        with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}):
            response = self.client.post(
                f"/api/chats/{chat_id}/plan",
                json={"provider": "google"},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("API key", response.json()["detail"])

    @patch("research_jobs.run_research_team", side_effect=_fake_research)
    def test_plan_error_is_reported_without_saving_plan(self, _run):
        job_id = self._start_job("Solar power")
        chat_id = self._wait_for_job(job_id)["result"]["chat"]["id"]

        with patch(
            "research_jobs.generate_research_plan",
            side_effect=RuntimeError("planner failed"),
        ):
            response = self.client.post(
                f"/api/chats/{chat_id}/plan",
                json={"provider": "ollama"},
            )
            snapshot = self._wait_for_job(response.json()["job_id"])

        self.assertEqual(snapshot["error"], "planner failed")
        self.assertIsNone(self.client.get(f"/api/chats/{chat_id}").json()["plan"])
        self.assertEqual(self._database_row_count(), 1)

    def test_cancel_stops_plan_without_saving(self):
        chat_id = self.database.cache_research(
            "Solar power",
            "Report [1]",
            citations=[{"id": 1, "title": "One", "url": "https://example.com/one", "cited": True}],
        )

        def slow_plan(topic, **kwargs):
            cancel_event = kwargs.get("cancel_event")
            started = time.time()
            while cancel_event and not cancel_event.is_set() and time.time() - started < 5:
                time.sleep(0.01)
            return {"content": "", "citations": []}

        with patch("research_jobs.generate_research_plan", side_effect=slow_plan):
            response = self.client.post(
                f"/api/chats/{chat_id}/plan",
                json={"provider": "ollama"},
            )
            job_id = response.json()["job_id"]
            deadline = time.time() + 5
            while time.time() < deadline:
                snapshot = self.client.get(f"/api/jobs/{job_id}").json()
                if snapshot["status"] == "running":
                    break
                time.sleep(0.02)
            cancel_response = self.client.post(f"/api/jobs/{job_id}/cancel")
            self.assertEqual(cancel_response.status_code, 200)
            snapshot = self._wait_for_job(job_id)

        self.assertTrue(snapshot["cancelled"])
        self.assertIsNone(snapshot["result"])
        self.assertIsNone(self.database.get_chat(chat_id)["plan"])
        self.assertEqual(self._database_row_count(), 1)


class ChatManagementTests(ApiTestCase):
    @patch("research_jobs.run_research_team", side_effect=_fake_research)
    def test_rename_and_delete_chat(self, _run):
        job_id = self._start_job("Solar power")
        chat_id = self._wait_for_job(job_id)["result"]["chat"]["id"]

        renamed = self.client.patch(
            f"/api/chats/{chat_id}", json={"topic": "Solar economics"}
        )
        self.assertEqual(renamed.status_code, 200)
        self.assertEqual(renamed.json()["topic"], "Solar economics")
        self.assertEqual(
            self.client.get(f"/api/chats/{chat_id}").json()["topic"],
            "Solar economics",
        )

        empty_name = self.client.patch(f"/api/chats/{chat_id}", json={"topic": "   "})
        self.assertEqual(empty_name.status_code, 422)

        deleted = self.client.delete(f"/api/chats/{chat_id}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(self.client.get(f"/api/chats/{chat_id}").status_code, 404)
        self.assertEqual(self._database_row_count(), 0)

    @patch("research_jobs.run_research_team", side_effect=_fake_research)
    def test_export_chat_as_markdown_and_text(self, _run):
        job_id = self._start_job("Solar power")
        chat_id = self._wait_for_job(job_id)["result"]["chat"]["id"]

        markdown = self.client.get(f"/api/chats/{chat_id}/export?format=md")
        self.assertEqual(markdown.status_code, 200)
        self.assertIn("## Solar power", markdown.text)
        self.assertIn("https://example.com/one", markdown.text)

        plaintext = self.client.get(f"/api/chats/{chat_id}/export?format=txt")
        self.assertEqual(plaintext.status_code, 200)
        self.assertNotIn("## Solar power", plaintext.text)
        self.assertIn("Solar power", plaintext.text)

        invalid = self.client.get(f"/api/chats/{chat_id}/export?format=docx")
        self.assertEqual(invalid.status_code, 422)

    @patch("research_jobs.run_research_team", side_effect=_fake_research)
    def test_export_all_reports_as_single_pdf(self, _run):
        first_job = self._start_job("Solar power")
        chat_id = self._wait_for_job(first_job)["result"]["chat"]["id"]
        follow_up = self._start_job("What are the main costs?", chat_id=chat_id)
        self._wait_for_job(follow_up)

        response = self.client.get(f"/api/chats/{chat_id}/export?format=pdf")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertIn(".pdf", response.headers["content-disposition"])
        self.assertTrue(response.content.startswith(b"%PDF"))

        text = _pdf_text(response.content)
        self.assertIn("Solar power", text)
        self.assertIn("What are the main costs?", text)
        self.assertIn("Report 1", text)
        self.assertIn("Report 2", text)
        self.assertIn("https://example.com/one", text)

    @patch("research_jobs.run_research_team", side_effect=_fake_research)
    def test_export_pdf_up_to_checkpoint(self, _run):
        first_job = self._start_job("Solar power")
        chat_id = self._wait_for_job(first_job)["result"]["chat"]["id"]
        follow_up = self._start_job("What are the main costs?", chat_id=chat_id)
        self._wait_for_job(follow_up)

        partial = self.client.get(
            f"/api/chats/{chat_id}/export?format=pdf&up_to=1"
        )
        self.assertEqual(partial.status_code, 200)
        text = _pdf_text(partial.content)
        self.assertIn("Solar power", text)
        self.assertIn("1 of 2 report(s)", text)
        self.assertNotIn("What are the main costs?", text)
        self.assertNotIn("Report 2", text)

        too_high = self.client.get(
            f"/api/chats/{chat_id}/export?format=pdf&up_to=3"
        )
        self.assertEqual(too_high.status_code, 422)
        zero = self.client.get(f"/api/chats/{chat_id}/export?format=pdf&up_to=0")
        self.assertEqual(zero.status_code, 422)
        self.assertEqual(
            self.client.get("/api/chats/999/export?format=pdf").status_code, 404
        )


def _pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


class UploadTests(ApiTestCase):
    def test_upload_multiple_pdfs_returns_metadata_without_text(self):
        pdf_bytes = SAMPLE_PDF.read_bytes()
        response = self.client.post(
            "/api/uploads",
            files=[
                ("files", ("paper-one.pdf", pdf_bytes, "application/pdf")),
                ("files", ("paper-two.pdf", pdf_bytes, "application/pdf")),
            ],
        )
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertEqual(len(data["uploads"]), 2)
        self.assertEqual(data["errors"], [])
        for upload in data["uploads"]:
            self.assertNotIn("text", upload)
            self.assertGreater(upload["char_count"], 0)
            self.assertIsNone(upload["chat_id"])

        listed = self.client.get("/api/uploads").json()["uploads"]
        self.assertEqual(len(listed), 2)
        removed = self.client.delete(f"/api/uploads/{listed[0]['id']}")
        self.assertEqual(removed.status_code, 200)
        remaining = self.client.get("/api/uploads").json()["uploads"]
        self.assertEqual(len(remaining), 1)

    def test_upload_links_to_chat_and_serves_original_pdf(self):
        chat_id = self.database.cache_research("Solar power", "Report [1]")
        with SAMPLE_PDF.open("rb") as pdf_file:
            pdf_bytes = pdf_file.read()
        response = self.client.post(
            "/api/uploads",
            data={"chat_id": str(chat_id)},
            files=[("files", ("sample.pdf", pdf_bytes, "application/pdf"))],
        )
        self.assertEqual(response.status_code, 201, response.text)
        upload = response.json()["uploads"][0]
        self.assertEqual(upload["chat_id"], chat_id)
        self.assertEqual(
            len(self.client.get(f"/api/uploads?chat_id={chat_id}").json()["uploads"]),
            1,
        )
        self.assertEqual(self.client.get("/api/uploads").json()["uploads"], [])

        file_response = self.client.get(f"/api/uploads/{upload['id']}/file")
        self.assertEqual(file_response.status_code, 200)
        self.assertEqual(file_response.headers["content-type"], "application/pdf")
        self.assertTrue(file_response.content.startswith(b"%PDF"))

        self.assertEqual(self.client.delete(f"/api/chats/{chat_id}").status_code, 200)
        self.assertEqual(
            self.client.get(f"/api/uploads?chat_id={chat_id}").json()["uploads"],
            [],
        )

    def test_invalid_pdf_and_missing_upload_return_errors(self):
        broken = self.client.post(
            "/api/uploads",
            files=[("files", ("broken.pdf", b"not a pdf", "application/pdf"))],
        )
        self.assertEqual(broken.status_code, 422)
        self.assertEqual(self.client.delete("/api/uploads/999").status_code, 404)
        self.assertEqual(self.client.get("/api/uploads/999/file").status_code, 404)
        missing_chat = self.client.post(
            "/api/uploads",
            data={"chat_id": "999"},
            files=[("files", ("sample.pdf", SAMPLE_PDF.read_bytes(), "application/pdf"))],
        )
        self.assertEqual(missing_chat.status_code, 404)

    @patch("research_jobs.run_research_team")
    def test_research_uses_uploaded_pdf_and_attaches_it_to_chat(self, run):
        captured = {}

        def recording_research(topic, **kwargs):
            captured["uploads"] = kwargs.get("uploads")
            return _fake_research(topic, **kwargs)

        run.side_effect = recording_research
        upload_response = self.client.post(
            "/api/uploads",
            files=[
                (
                    "files",
                    ("paper.pdf", SAMPLE_PDF.read_bytes(), "application/pdf"),
                )
            ],
        )
        upload_id = upload_response.json()["uploads"][0]["id"]

        job_id = self._start_job("Effectuation", upload_ids=[upload_id])
        snapshot = self._wait_for_job(job_id)
        self.assertIsNone(snapshot["error"])
        chat_id = snapshot["result"]["chat"]["id"]

        uploads = captured["uploads"]
        self.assertEqual(len(uploads), 1)
        self.assertEqual(uploads[0]["source_tier"], "user_document")
        self.assertEqual(uploads[0]["title"], "paper.pdf")
        self.assertEqual(uploads[0]["url"], f"/api/uploads/{upload_id}/file")
        self.assertIn("What is effectuation?", uploads[0]["snippet"])
        attached = self.database.get_uploads(chat_id)
        self.assertEqual([item["id"] for item in attached], [upload_id])

    @patch("research_jobs.run_research_team")
    def test_pending_pdf_is_used_when_no_upload_ids_are_sent(self, run):
        captured = {}

        def recording_research(topic, **kwargs):
            captured["uploads"] = kwargs.get("uploads")
            return _fake_research(topic, **kwargs)

        run.side_effect = recording_research
        upload_response = self.client.post(
            "/api/uploads",
            files=[
                (
                    "files",
                    ("pending.pdf", SAMPLE_PDF.read_bytes(), "application/pdf"),
                )
            ],
        )
        upload_id = upload_response.json()["uploads"][0]["id"]

        job_id = self._start_job("Effectuation")
        snapshot = self._wait_for_job(job_id)
        self.assertEqual(len(captured["uploads"]), 1)
        chat_id = snapshot["result"]["chat"]["id"]
        self.assertEqual(
            [item["id"] for item in self.database.get_uploads(chat_id)],
            [upload_id],
        )


class PdfAndLoggingTests(ApiTestCase):
    def test_pdf_extraction_returns_text(self):
        with SAMPLE_PDF.open("rb") as pdf_file:
            response = self.client.post(
                "/api/pdf/extract",
                files={"file": ("sample.pdf", pdf_file, "application/pdf")},
            )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertIn("What is effectuation?", data["text"])
        self.assertEqual(data["char_count"], len(data["text"]))

    def test_invalid_pdf_returns_422(self):
        response = self.client.post(
            "/api/pdf/extract",
            files={"file": ("broken.pdf", b"not a pdf", "application/pdf")},
        )
        self.assertEqual(response.status_code, 422)

    def test_client_log_is_written_and_readable(self):
        marker = "client_marker_12345"
        post = self.client.post(
            "/api/logs",
            json={"level": "error", "message": marker, "context": {"path": "/x"}},
        )
        self.assertEqual(post.status_code, 200)

        logs = self.client.get("/api/logs?event=client_log&limit=20")
        self.assertEqual(logs.status_code, 200)
        data = logs.json()
        self.assertTrue(
            any(marker in entry["message"] for entry in data["entries"]),
            data,
        )
        self.assertIn("summary", data)

    def test_api_requests_are_logged_with_method_path_status_and_duration(self):
        self.client.get("/api/health")
        logs = self.client.get("/api/logs?event=api_request&limit=50").json()
        health_entries = [
            entry
            for entry in logs["entries"]
            if "path=/api/health" in entry["message"]
        ]
        self.assertTrue(health_entries, logs)
        message = health_entries[-1]["message"]
        self.assertIn("method=GET", message)
        self.assertIn("status=200", message)
        self.assertIn("duration_ms=", message)


if __name__ == "__main__":
    unittest.main()
