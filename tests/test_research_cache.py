import hashlib
import sys
import sqlite3
import tempfile
import unittest
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from database import Database
from research_service import (
    append_follow_up,
    build_chat_sources,
    build_history_text,
    get_or_run_research,
)


class ResearchCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(str(Path(self.temp_dir.name) / "cache.db"))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_topic_hash_trims_lowercases_and_collapses_whitespace(self):
        expected_hash = hashlib.sha256(b"ai agents").hexdigest()

        self.assertEqual(Database._hash_topic(" AI Agents "), expected_hash)
        self.assertEqual(Database._hash_topic("ai agents"), expected_hash)
        self.assertEqual(Database._hash_topic("AI   Agents"), expected_hash)

    def test_cache_hit_skips_workflow_and_returns_under_one_second(self):
        self.database.cache_research("Conflict  Resolution", "cached report")
        run_workflow = Mock(side_effect=AssertionError("workflow must not run"))

        started = perf_counter()
        result = get_or_run_research("  conflict resolution  ", self.database, run_workflow)
        elapsed = perf_counter() - started

        self.assertEqual(result["report"], "cached report")
        self.assertTrue(result["cached"])
        self.assertEqual(run_workflow.call_count, 0)
        self.assertLess(elapsed, 1.0)

    def test_cache_is_scoped_to_the_selected_model(self):
        google_workflow = Mock(return_value={"final_report": "Gemini report"})
        ollama_workflow = Mock(return_value={"final_report": "Ollama report"})

        google_result = get_or_run_research(
            "same topic",
            self.database,
            google_workflow,
            cache_namespace="google:gemini",
        )
        ollama_result = get_or_run_research(
            "same topic",
            self.database,
            ollama_workflow,
            cache_namespace="ollama:qwen3.5:4b",
        )

        self.assertEqual(google_result["report"], "Gemini report")
        self.assertEqual(ollama_result["report"], "Ollama report")
        self.assertFalse(google_result["cached"])
        self.assertFalse(ollama_result["cached"])

        cached_ollama = get_or_run_research(
            "same topic",
            self.database,
            Mock(side_effect=AssertionError("cached report should be reused")),
            cache_namespace="ollama:qwen3.5:4b",
        )
        self.assertEqual(cached_ollama["report"], "Ollama report")
        self.assertTrue(cached_ollama["cached"])

    def test_new_report_is_stored_with_hash_and_timestamp(self):
        run_workflow = Mock(return_value={"final_report": "new report"})

        result = get_or_run_research("new topic", self.database, run_workflow)

        self.assertEqual(run_workflow.call_count, 1)
        self.assertIsNotNone(result["id"])
        self.assertEqual(result["report"], "new report")
        self.assertFalse(result["cached"])

        cached = self.database.get_cached_report(" NEW   TOPIC ")
        self.assertEqual(cached["id"], result["id"])
        self.assertEqual(cached["report"], "new report")
        self.assertTrue(cached["date"])

        with self.database._connection() as connection:
            row = connection.execute(
                "SELECT topic_hash, created_at FROM research_cache WHERE topic_hash = ?",
                (Database._hash_topic("new topic"),)
            ).fetchone()

        self.assertIsNotNone(row)
        self.assertEqual(row[0], Database._hash_topic("new topic"))
        self.assertTrue(row[1])

    def test_rename_and_delete_target_only_the_selected_report(self):
        first_id = self.database.cache_research("same topic", "first report")
        second_id = self.database.cache_research("same topic", "second report")

        self.database.rename_report(first_id, "Renamed report")
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            self.database.rename_report(first_id, "  ")

        self.database.delete_report(second_id)

        reports = self.database.get_recent_research()
        self.assertEqual(
            [(report["id"], report["topic"]) for report in reports],
            [(first_id, "Renamed report")],
        )
        cached = self.database.get_cached_report("same topic")
        self.assertEqual(cached["id"], first_id)
        self.assertEqual(cached["topic"], "Renamed report")
        self.assertEqual(cached["report"], "first report")

    def test_history_query_uses_created_at_index(self):
        with self.database._connection() as connection:
            plan = connection.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT topic, report, created_at
                FROM research_cache
                WHERE LTRIM(report) NOT LIKE 'Error generating report:%'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (10,),
            ).fetchall()

        self.assertTrue(
            any("idx_research_cache_created_at" in row[3] for row in plan),
            plan,
        )

    def test_cached_error_report_is_removed_and_retried(self):
        error_report = "Error generating report: writer prompt failed"
        self.database.cache_research("failed topic", error_report)
        run_workflow = Mock(return_value={"final_report": "recovered report"})

        result = get_or_run_research("failed topic", self.database, run_workflow)

        self.assertEqual(run_workflow.call_count, 1)
        self.assertEqual(result["report"], "recovered report")
        self.assertFalse(result["cached"])
        self.assertEqual(
            self.database.get_cached_report("failed topic")["report"],
            "recovered report",
        )

    def test_workflow_error_text_is_not_cached_as_a_report(self):
        run_workflow = Mock(
            return_value={"final_report": "Error generating report: writer failed"}
        )

        result = get_or_run_research("failed topic", self.database, run_workflow)

        self.assertIsNone(result)
        self.assertIsNone(self.database.get_cached_report("failed topic"))

    def test_failed_reports_are_not_shown_in_recent_history(self):
        self.database.cache_research(
            "failed topic",
            "Error generating report: writer prompt failed",
        )
        self.database.cache_research("successful topic", "valid report")

        recent_reports = self.database.get_recent_research()

        self.assertEqual([report["topic"] for report in recent_reports], ["successful topic"])

    def test_append_turn_keeps_one_database_row_per_chat(self):
        chat_id = self.database.cache_research(
            "Solar power",
            "First report [1]",
            citations=[{"id": 1, "title": "One", "url": "https://example.com/one", "cited": True}],
        )

        updated = self.database.append_turn(
            chat_id,
            "What are the costs?",
            "Second report [1]",
            citations=[{"id": 1, "title": "Two", "url": "https://example.com/two", "cited": True}],
        )

        self.assertEqual(updated["id"], chat_id)
        self.assertEqual(updated["turn_count"], 2)
        self.assertEqual([turn["question"] for turn in updated["messages"]], ["Solar power", "What are the costs?"])
        self.assertEqual(updated["report"], "Second report [1]")
        self.assertEqual(updated["citations"][0]["url"], "https://example.com/two")

        with self.database._connection() as connection:
            row_count = connection.execute("SELECT COUNT(*) FROM research_cache").fetchone()[0]
        self.assertEqual(row_count, 1)

        chat = self.database.get_chat(chat_id)
        self.assertEqual(chat["turn_count"], 2)
        self.assertIsNone(self.database.get_chat(9999))

    def test_append_turn_rejects_unknown_chat(self):
        with self.assertRaises(KeyError):
            self.database.append_turn(9999, "Question", "Report")

    def test_save_research_plan_updates_same_row_without_new_chat(self):
        chat_id = self.database.cache_research(
            "Solar power",
            "First report [1]",
            citations=[{"id": 1, "title": "One", "url": "https://example.com/one", "cited": True}],
        )
        plan_citations = [
            {"id": 1, "title": "One", "url": "https://example.com/one", "cited": True}
        ]

        updated = self.database.save_research_plan(
            chat_id,
            "## Problem Statement\n\nPlan [1].\n\n## Sources\n\n[1] One",
            plan_citations,
        )

        self.assertEqual(updated["id"], chat_id)
        self.assertEqual(updated["turn_count"], 1)
        self.assertEqual(updated["plan"]["citations"][0]["url"], "https://example.com/one")
        self.assertIn("## Problem Statement", updated["plan"]["content"])
        self.assertTrue(updated["plan"]["created_at"])

        with self.database._connection() as connection:
            row_count = connection.execute("SELECT COUNT(*) FROM research_cache").fetchone()[0]
        self.assertEqual(row_count, 1)
        self.assertEqual(
            self.database.get_chat(chat_id)["plan"]["content"],
            updated["plan"]["content"],
        )
        self.assertIsNone(self.database.get_chat(chat_id)["messages"][0].get("plan"))

        with self.assertRaises(KeyError):
            self.database.save_research_plan(9999, "Plan")

    def test_build_chat_sources_dedupes_across_turns(self):
        chat = {
            "messages": [
                {
                    "citations": [
                        {"id": 1, "title": "One", "url": "https://example.com/one"},
                        {"id": 2, "title": "Two", "url": "https://example.com/two"},
                    ]
                },
                {
                    "citations": [
                        {"id": 1, "title": "One again", "url": "https://example.com/one"},
                        {"id": 2, "title": "Three", "url": "https://example.com/three"},
                    ]
                },
            ]
        }

        sources = build_chat_sources(chat)

        self.assertEqual(
            [source["url"] for source in sources],
            [
                "https://example.com/one",
                "https://example.com/two",
                "https://example.com/three",
            ],
        )
        self.assertEqual(sources[0]["title"], "One")
        self.assertEqual(build_chat_sources({"messages": []}), [])
        self.assertEqual(build_chat_sources({"messages": [{"citations": []}]}), [])

    def test_follow_up_uses_chat_history_and_appends_turn(self):
        chat_id = self.database.cache_research("Solar power", "First report [1]")
        captured = {}

        def run_workflow(chat):
            captured["history"] = build_history_text(chat["messages"])
            captured["topic"] = chat["topic"]
            return {
                "final_report": "Second report [1]",
                "citations": [{"id": 1, "title": "One", "url": "https://example.com/one", "cited": True}],
            }

        result = append_follow_up(chat_id, "What are the costs?", self.database, run_workflow)

        self.assertEqual(result["chat"]["id"], chat_id)
        self.assertEqual(result["chat"]["turn_count"], 2)
        self.assertEqual(result["turn"]["question"], "What are the costs?")
        self.assertEqual(result["turn"]["report"], "Second report [1]")
        self.assertIn("Solar power", captured["history"])
        self.assertIn("First report", captured["history"])
        self.assertEqual(captured["topic"], "Solar power")

    def test_cancelled_or_failed_follow_up_does_not_append_a_turn(self):
        chat_id = self.database.cache_research("Solar power", "First report [1]")

        cancelled = append_follow_up(
            chat_id,
            "More details",
            self.database,
            lambda _chat: {"cancelled": True, "final_report": ""},
        )
        failed = append_follow_up(
            chat_id,
            "More details",
            self.database,
            lambda _chat: {"final_report": "Error generating report: failed"},
        )

        self.assertIsNone(cancelled)
        self.assertIsNone(failed)
        self.assertEqual(self.database.get_chat(chat_id)["turn_count"], 1)

    def test_history_text_limits_old_turns(self):
        turns = [
            {"question": f"Question {index}", "report": f"Report {index}\n\n## Sources\n\n[1] x"}
            for index in range(5)
        ]

        history = build_history_text(turns)

        self.assertNotIn("Question 0", history)
        self.assertNotIn("Question 1", history)
        self.assertIn("Question 4", history)
        self.assertNotIn("## Sources", history)

    def test_existing_database_rows_are_backfilled_with_topic_hashes(self):
        old_db_path = str(Path(self.temp_dir.name) / "old_cache.db")
        connection = sqlite3.connect(old_db_path)
        with connection:
            connection.execute(
                """
                CREATE TABLE research_cache (
                    id INTEGER PRIMARY KEY,
                    topic TEXT NOT NULL,
                    report TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                "INSERT INTO research_cache (topic, report) VALUES (?, ?)",
                ("Existing Topic", "existing report"),
            )
        connection.close()

        migrated_database = Database(old_db_path)

        cached = migrated_database.get_cached_report("existing topic")
        self.assertIsNotNone(cached)
        self.assertEqual(cached["report"], "existing report")
        self.assertEqual(cached["turn_count"], 1)
        self.assertEqual(cached["messages"][0]["question"], "Existing Topic")
        self.assertTrue(cached["updated_at"])

        chat = migrated_database.get_chat(cached["id"])
        self.assertEqual(chat["messages"][0]["report"], "existing report")
        self.assertIsNone(chat["plan"])


if __name__ == "__main__":
    unittest.main()
