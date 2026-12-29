"""Inspect SearchPro logs from the terminal or the API.

Examples:
    python src/log_tools.py --level WARNING --limit 50
    python src/log_tools.py --event research_job_failed
    python src/log_tools.py --summary
"""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import List, Optional

from app_logging import log_file_path

LOG_LINE_PATTERN = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) "
    r"(?P<level>[A-Z]+) (?P<logger>[^:]+): (?P<message>.*)$"
)
LEVEL_ORDER = {
    "DEBUG": 10,
    "INFO": 20,
    "WARNING": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}


def parse_log_line(line: str) -> Optional[dict]:
    match = LOG_LINE_PATTERN.match(line.strip())
    if not match:
        return None
    message = match.group("message")
    event = message.split(" ", 1)[0] if message else ""
    return {
        "timestamp": match.group("timestamp"),
        "level": match.group("level"),
        "logger": match.group("logger"),
        "event": event,
        "message": message,
    }


def read_log_entries(
    limit: int = 100,
    level: Optional[str] = None,
    event: Optional[str] = None,
    path: Optional[Path] = None,
) -> List[dict]:
    """Return recent parsed log entries, newest last, filtered by level/event."""
    log_path = Path(path) if path else log_file_path()
    if not log_path.exists():
        return []

    minimum_level = LEVEL_ORDER.get((level or "").upper()) if level else None
    entries = []
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()[-5000:]
    for line in lines:
        entry = parse_log_line(line)
        if entry is None:
            continue
        if minimum_level is not None:
            if LEVEL_ORDER.get(entry["level"], 0) < minimum_level:
                continue
        if event and event.lower() not in entry["event"].lower():
            continue
        entries.append(entry)
    if limit:
        entries = entries[-limit:]
    return entries


def summarize_entries(entries: List[dict]) -> dict:
    levels = Counter(entry["level"] for entry in entries)
    events = Counter(entry["event"] for entry in entries)
    return {
        "entry_count": len(entries),
        "levels": dict(levels),
        "top_events": events.most_common(10),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect SearchPro log entries.")
    parser.add_argument("--limit", type=int, default=50, help="Number of entries to show.")
    parser.add_argument("--level", default=None, help="Minimum level: INFO, WARNING, ERROR.")
    parser.add_argument("--event", default=None, help="Filter by event name substring.")
    parser.add_argument("--path", default=None, help="Path to the log file.")
    parser.add_argument("--summary", action="store_true", help="Show counts instead of lines.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args(argv)

    entries = read_log_entries(
        limit=args.limit,
        level=args.level,
        event=args.event,
        path=Path(args.path) if args.path else None,
    )
    if args.summary:
        print(json.dumps(summarize_entries(entries), indent=2))
        return 0
    if args.json:
        print(json.dumps(entries, indent=2))
        return 0
    for entry in entries:
        print(f"{entry['timestamp']} {entry['level']:<8} {entry['message']}")
    if not entries:
        print(f"No log entries found in {args.path or log_file_path()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
