"""SQLite storage for research chats.

One row in ``research_cache`` is one chat entry.  All questions asked in the
same chat (the first question and every follow-up) are stored as turns inside
that same row, in the ``messages`` JSON column.  A follow-up never creates a
new database entry.
"""

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, List, Optional

from app_logging import log_event, log_exception


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Database:
    def __init__(self, db_path="research_cache.db"):
        self.db_path = db_path
        os.makedirs(
            os.path.dirname(os.path.abspath(db_path)) if os.path.dirname(db_path) else ".",
            exist_ok=True,
        )
        self.init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path)
        try:
            with connection:
                yield connection
        except sqlite3.Error as error:
            log_exception("db_error", error, operation="sqlite")
            raise
        finally:
            connection.close()

    def init_db(self):
        """Create tables and migrate older databases in place."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_cache (
                    id INTEGER PRIMARY KEY,
                    topic TEXT NOT NULL,
                    topic_hash TEXT,
                    report TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(research_cache)")
            }
            if "topic_hash" not in columns:
                conn.execute("ALTER TABLE research_cache ADD COLUMN topic_hash TEXT")
            if "messages" not in columns:
                conn.execute("ALTER TABLE research_cache ADD COLUMN messages TEXT")
            if "updated_at" not in columns:
                conn.execute("ALTER TABLE research_cache ADD COLUMN updated_at TEXT")
            if "plan" not in columns:
                conn.execute("ALTER TABLE research_cache ADD COLUMN plan TEXT")

            unhashed_rows = conn.execute(
                "SELECT id, topic FROM research_cache WHERE topic_hash IS NULL OR topic_hash = ''"
            ).fetchall()
            conn.executemany(
                "UPDATE research_cache SET topic_hash = ? WHERE id = ?",
                [(self._hash_topic(topic), row_id) for row_id, topic in unhashed_rows],
            )

            legacy_rows = conn.execute(
                "SELECT id, topic, report, created_at FROM research_cache "
                "WHERE messages IS NULL OR messages = ''"
            ).fetchall()
            for row_id, topic, report, created_at in legacy_rows:
                turn = self._build_turn(topic, report, [], created_at or _utc_now())
                conn.execute(
                    "UPDATE research_cache SET messages = ?, updated_at = COALESCE(updated_at, ?) "
                    "WHERE id = ?",
                    (json.dumps([turn], ensure_ascii=False), created_at or _utc_now(), row_id),
                )
            conn.execute(
                "UPDATE research_cache SET updated_at = COALESCE(updated_at, created_at)"
            )

            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_topic_hash
                ON research_cache(topic_hash)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_research_cache_created_at
                ON research_cache(created_at)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploads (
                    id INTEGER PRIMARY KEY,
                    chat_id INTEGER,
                    filename TEXT NOT NULL,
                    text TEXT NOT NULL,
                    pdf_data BLOB,
                    char_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_uploads_chat_id
                ON uploads(chat_id)
                """
            )
            conn.commit()

    @staticmethod
    def _hash_topic(topic: str, cache_namespace: Optional[str] = None) -> str:
        normalized_topic = " ".join(topic.lower().split())
        if cache_namespace:
            namespace = cache_namespace.strip().lower()
            normalized_topic = f"{namespace}\0{normalized_topic}"
        return hashlib.sha256(normalized_topic.encode("utf-8")).hexdigest()

    @staticmethod
    def _build_turn(
        question: str,
        report: str,
        citations: Optional[List[dict]],
        created_at: str,
    ) -> dict:
        return {
            "id": uuid.uuid4().hex,
            "question": question,
            "report": report,
            "citations": citations or [],
            "created_at": created_at,
        }

    @staticmethod
    def _parse_plan(raw_plan: Optional[str]) -> Optional[dict]:
        if not raw_plan:
            return None
        try:
            parsed = json.loads(raw_plan)
        except (ValueError, TypeError):
            return None
        if not isinstance(parsed, dict):
            return None
        return parsed

    @staticmethod
    def _parse_messages(
        raw_messages: Optional[str],
        topic: str,
        report: str,
        created_at: str,
    ) -> List[dict]:
        if raw_messages:
            try:
                parsed = json.loads(raw_messages)
                if isinstance(parsed, list) and parsed:
                    return parsed
            except (ValueError, TypeError):
                pass
        return [Database._build_turn(topic, report, [], created_at or _utc_now())]

    @classmethod
    def _row_to_entry(cls, row) -> dict:
        row_id, topic, report, created_at, updated_at, raw_messages, raw_plan = row
        messages = cls._parse_messages(raw_messages, topic, report, created_at)
        last_turn = messages[-1] if messages else {}
        return {
            "id": row_id,
            "topic": topic,
            "report": report,
            "date": created_at,
            "created_at": created_at,
            "updated_at": updated_at or created_at,
            "messages": messages,
            "citations": last_turn.get("citations", []),
            "turn_count": len(messages),
            "plan": cls._parse_plan(raw_plan),
        }

    def cache_research(
        self,
        topic: str,
        report: str,
        cache_namespace: Optional[str] = None,
        citations: Optional[List[dict]] = None,
        question: Optional[str] = None,
    ):
        now = _utc_now()
        turn = self._build_turn(question or topic, report, citations, now)
        with self._connection() as conn:
            cursor = conn.execute(
                "INSERT INTO research_cache "
                "(topic, topic_hash, report, messages, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    topic,
                    self._hash_topic(topic, cache_namespace),
                    report,
                    json.dumps([turn], ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.commit()
            chat_id = cursor.lastrowid
        log_event("db_chat_created", chat_id=chat_id, turns=1)
        return chat_id

    def append_turn(
        self,
        chat_id: int,
        question: str,
        report: str,
        citations: Optional[List[dict]] = None,
    ) -> dict:
        """Append a follow-up turn to an existing chat row. No new row is created."""
        now = _utc_now()
        turn = self._build_turn(question, report, citations, now)
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id, topic, report, created_at, updated_at, messages, plan "
                "FROM research_cache WHERE id = ?",
                (chat_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Report {chat_id} does not exist.")
            entry = self._row_to_entry(row)
            messages = entry["messages"] + [turn]
            conn.execute(
                "UPDATE research_cache SET messages = ?, report = ?, updated_at = ? WHERE id = ?",
                (json.dumps(messages, ensure_ascii=False), report, now, chat_id),
            )
            conn.commit()
        log_event("db_turn_appended", chat_id=chat_id, turn_count=len(messages))
        return {
            **entry,
            "report": report,
            "updated_at": now,
            "messages": messages,
            "citations": turn["citations"],
            "turn_count": len(messages),
        }

    def save_research_plan(
        self,
        chat_id: int,
        content: str,
        citations: Optional[List[dict]] = None,
    ) -> dict:
        """Store a research plan on an existing chat row. No new row is created."""
        now = _utc_now()
        plan = {
            "content": content,
            "citations": citations or [],
            "created_at": now,
        }
        with self._connection() as conn:
            cursor = conn.execute(
                "UPDATE research_cache SET plan = ?, updated_at = ? WHERE id = ?",
                (json.dumps(plan, ensure_ascii=False), now, chat_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Report {chat_id} does not exist.")
            conn.commit()
        log_event("db_research_plan_saved", chat_id=chat_id)
        return self.get_chat(chat_id)

    def rename_report(self, report_id: int, topic: str):
        renamed_topic = topic.strip()
        if not renamed_topic:
            raise ValueError("Report name cannot be empty.")

        with self._connection() as conn:
            cursor = conn.execute(
                "UPDATE research_cache SET topic = ?, updated_at = ? WHERE id = ?",
                (renamed_topic, _utc_now(), report_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Report {report_id} does not exist.")
            conn.commit()
        log_event("db_chat_renamed", chat_id=report_id)

    def delete_report(self, report_id: int):
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM research_cache WHERE id = ?",
                (report_id,),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Report {report_id} does not exist.")
            conn.execute("DELETE FROM uploads WHERE chat_id = ?", (report_id,))
            conn.commit()
        log_event("db_chat_deleted", chat_id=report_id)

    @staticmethod
    def _upload_metadata(row) -> dict:
        upload_id, chat_id, filename, char_count, created_at = row
        return {
            "id": upload_id,
            "chat_id": chat_id,
            "filename": filename,
            "char_count": char_count,
            "created_at": created_at,
        }

    def add_upload(
        self,
        filename: str,
        text: str,
        pdf_data=None,
        chat_id: Optional[int] = None,
    ) -> dict:
        now = _utc_now()
        with self._connection() as conn:
            cursor = conn.execute(
                "INSERT INTO uploads "
                "(chat_id, filename, text, pdf_data, char_count, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (chat_id, filename, text, pdf_data, len(text), now),
            )
            conn.commit()
            upload_id = cursor.lastrowid
        log_event(
            "db_upload_created",
            upload_id=upload_id,
            chat_id=chat_id,
            chars=len(text),
        )
        return {
            "id": upload_id,
            "chat_id": chat_id,
            "filename": filename,
            "char_count": len(text),
            "created_at": now,
        }

    def get_uploads(self, chat_id: Optional[int] = None) -> List[dict]:
        """List upload metadata for a chat, or pending uploads when chat_id is None."""
        with self._connection() as conn:
            if chat_id is None:
                rows = conn.execute(
                    "SELECT id, chat_id, filename, char_count, created_at "
                    "FROM uploads WHERE chat_id IS NULL ORDER BY id"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, chat_id, filename, char_count, created_at "
                    "FROM uploads WHERE chat_id = ? ORDER BY id",
                    (chat_id,),
                ).fetchall()
        return [self._upload_metadata(row) for row in rows]

    def get_uploads_with_text(
        self,
        chat_id: Optional[int] = None,
        upload_ids: Optional[List[int]] = None,
    ) -> List[dict]:
        """Return uploads with extracted text for research."""
        with self._connection() as conn:
            if upload_ids:
                unique_ids = list(dict.fromkeys(int(i) for i in upload_ids))
                placeholders = ",".join("?" for _ in unique_ids)
                rows = conn.execute(
                    "SELECT id, chat_id, filename, text, char_count, created_at "
                    f"FROM uploads WHERE id IN ({placeholders}) ORDER BY id",
                    tuple(unique_ids),
                ).fetchall()
            elif chat_id is None:
                rows = conn.execute(
                    "SELECT id, chat_id, filename, text, char_count, created_at "
                    "FROM uploads WHERE chat_id IS NULL ORDER BY id"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, chat_id, filename, text, char_count, created_at "
                    "FROM uploads WHERE chat_id = ? ORDER BY id",
                    (chat_id,),
                ).fetchall()
        return [
            {
                "id": row[0],
                "chat_id": row[1],
                "filename": row[2],
                "text": row[3] or "",
                "char_count": row[4],
                "created_at": row[5],
            }
            for row in rows
        ]

    def get_upload_file(self, upload_id: int) -> Optional[dict]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT filename, pdf_data FROM uploads WHERE id = ?",
                (upload_id,),
            ).fetchone()
        if row is None:
            return None
        return {"filename": row[0], "pdf_data": row[1]}

    def attach_uploads(self, upload_ids: List[int], chat_id: int) -> int:
        unique_ids = [int(i) for i in dict.fromkeys(upload_ids or [])]
        if not unique_ids:
            return 0
        placeholders = ",".join("?" for _ in unique_ids)
        with self._connection() as conn:
            cursor = conn.execute(
                f"UPDATE uploads SET chat_id = ? WHERE id IN ({placeholders})",
                (chat_id, *unique_ids),
            )
            conn.commit()
            updated = cursor.rowcount
        log_event("db_uploads_attached", chat_id=chat_id, uploads=updated)
        return updated

    def delete_upload(self, upload_id: int) -> bool:
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM uploads WHERE id = ?",
                (upload_id,),
            )
            conn.commit()
            deleted = cursor.rowcount > 0
        if deleted:
            log_event("db_upload_deleted", upload_id=upload_id)
        return deleted

    def delete_cached_report(
        self,
        topic: str,
        report: str,
        cache_namespace: Optional[str] = None,
    ):
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM research_cache WHERE topic_hash = ? AND report = ?",
                (self._hash_topic(topic, cache_namespace), report),
            )
            conn.commit()

    def get_cached_report(
        self,
        topic: str,
        cache_namespace: Optional[str] = None,
    ) -> Optional[dict]:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT id, topic, report, created_at, updated_at, messages, plan
                FROM research_cache
                WHERE topic_hash = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (self._hash_topic(topic, cache_namespace),),
            ).fetchone()

        if row is None:
            return None
        return self._row_to_entry(row)

    def get_chat(self, chat_id: int) -> Optional[dict]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id, topic, report, created_at, updated_at, messages, plan "
                "FROM research_cache WHERE id = ?",
                (chat_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def get_recent_research(self, limit: int = 10) -> list:
        with self._connection() as conn:
            result = conn.execute(
                """
                SELECT id, topic, report, created_at, updated_at, messages, plan
                FROM research_cache
                WHERE LTRIM(report) NOT LIKE 'Error generating report:%'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            return [self._row_to_entry(row) for row in result]

    def get_chats(self, limit: int = 50) -> list:
        return self.get_recent_research(limit=limit)
