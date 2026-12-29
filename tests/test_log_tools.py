import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from log_tools import parse_log_line, read_log_entries, summarize_entries


SAMPLE_LOG = "\n".join(
    [
        "2026-12-27 10:00:00,123 INFO searchpro: api_started version=2.0.0",
        "2026-12-27 10:00:01,456 INFO searchpro: research_job_started provider=ollama model=qwen3.5:4b",
        "2026-12-27 10:00:02,789 WARNING searchpro: search_api_failed error_type=ConnectionError",
        "2026-12-27 10:00:03,000 ERROR searchpro: research_job_failed error_type=RuntimeError",
        "not a log line",
    ]
)


class LogToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "test.log"
        self.log_path.write_text(SAMPLE_LOG, encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_parse_log_line_extracts_event(self):
        entry = parse_log_line(
            "2026-12-27 10:00:01,456 INFO searchpro: research_job_started provider=ollama"
        )
        self.assertEqual(entry["level"], "INFO")
        self.assertEqual(entry["event"], "research_job_started")
        self.assertIn("provider=ollama", entry["message"])

    def test_parse_log_line_ignores_other_lines(self):
        self.assertIsNone(parse_log_line("plain text"))

    def test_read_entries_filters_by_level_and_event(self):
        warning_or_higher = read_log_entries(level="WARNING", path=self.log_path)
        self.assertEqual(
            [entry["event"] for entry in warning_or_higher],
            ["search_api_failed", "research_job_failed"],
        )

        job_entries = read_log_entries(event="research_job", path=self.log_path)
        self.assertEqual(
            [entry["event"] for entry in job_entries],
            ["research_job_started", "research_job_failed"],
        )

    def test_read_entries_respects_limit(self):
        entries = read_log_entries(limit=2, path=self.log_path)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[-1]["event"], "research_job_failed")

    def test_missing_log_file_returns_empty_list(self):
        self.assertEqual(
            read_log_entries(path=Path(self.temp_dir.name) / "missing.log"),
            [],
        )

    def test_summary_counts_levels_and_events(self):
        summary = summarize_entries(read_log_entries(path=self.log_path))
        self.assertEqual(summary["entry_count"], 4)
        self.assertEqual(summary["levels"]["INFO"], 2)
        self.assertEqual(summary["levels"]["ERROR"], 1)


if __name__ == "__main__":
    unittest.main()
