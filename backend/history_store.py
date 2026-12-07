"""Thread-safe SQLite store for classroom questions, citations, and stats.

Kept strictly separate from the read-only textbook database so classroom
logging never writes to Stage 1-3 textbook files.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS qa_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    query_language TEXT NOT NULL,
    class_filter TEXT NOT NULL,
    found INTEGER NOT NULL CHECK (found IN (0, 1)),
    abstained INTEGER NOT NULL CHECK (abstained IN (0, 1)),
    abstention_reason TEXT,
    answer_text TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    formatted_citations_json TEXT NOT NULL,
    ocr_review_needed INTEGER NOT NULL DEFAULT 0 CHECK (ocr_review_needed IN (0, 1)),
    ocr_review_count INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_qa_history_created_at ON qa_history (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_qa_history_class_filter ON qa_history (class_filter);
CREATE INDEX IF NOT EXISTS idx_qa_history_abstained ON qa_history (abstained);
"""


class ClassroomHistoryStore:
    """Thread-safe SQLite repository using WAL mode for concurrent reads/writes."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()

    def record_interaction(self, tutor_result: dict[str, Any]) -> dict[str, Any]:
        """Persist one student QA interaction and return record metadata."""
        created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        class_filter = tutor_result.get("class_filter") or "all"
        found = bool(tutor_result.get("found"))
        abstained = not found
        latency_ms = float((tutor_result.get("latency_ms") or {}).get("total", 0.0))

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO qa_history (
                    question,
                    query_language,
                    class_filter,
                    found,
                    abstained,
                    abstention_reason,
                    answer_text,
                    citations_json,
                    formatted_citations_json,
                    ocr_review_needed,
                    ocr_review_count,
                    latency_ms,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(tutor_result.get("query", "")).strip(),
                    str(tutor_result.get("query_language", "unknown")),
                    str(class_filter),
                    1 if found else 0,
                    1 if abstained else 0,
                    tutor_result.get("abstention_reason"),
                    str(tutor_result.get("answer_text", "")),
                    json.dumps(tutor_result.get("citations") or [], ensure_ascii=False),
                    json.dumps(
                        tutor_result.get("formatted_citations") or [],
                        ensure_ascii=False,
                    ),
                    1 if tutor_result.get("ocr_review_needed") else 0,
                    int(tutor_result.get("ocr_review_count") or 0),
                    latency_ms,
                    created_at,
                ),
            )
            self._conn.commit()
            record_id = int(cur.lastrowid)

        return {"id": record_id, "created_at": created_at, "abstained": abstained}

    def get_history(
        self,
        limit: int = 20,
        class_filter: str | None = None,
        abstained: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent classroom interactions ordered newest-first."""
        safe_limit = max(1, min(int(limit), 100))
        clauses: list[str] = []
        params: list[Any] = []

        if class_filter:
            clauses.append("class_filter = ?")
            params.append(class_filter)
        if abstained is not None:
            clauses.append("abstained = ?")
            params.append(1 if abstained else 0)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                id,
                question,
                query_language,
                class_filter,
                found,
                abstained,
                abstention_reason,
                answer_text,
                citations_json,
                formatted_citations_json,
                ocr_review_needed,
                ocr_review_count,
                latency_ms,
                created_at
            FROM qa_history
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(safe_limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        return [
            {
                "id": int(r["id"]),
                "question": r["question"],
                "query_language": r["query_language"],
                "class_filter": None if r["class_filter"] == "all" else r["class_filter"],
                "found": bool(r["found"]),
                "abstained": bool(r["abstained"]),
                "abstention_reason": r["abstention_reason"],
                "answer_text": r["answer_text"],
                "citations": json.loads(r["citations_json"]),
                "formatted_citations": json.loads(r["formatted_citations_json"]),
                "ocr_review_needed": bool(r["ocr_review_needed"]),
                "ocr_review_count": int(r["ocr_review_count"]),
                "latency_ms": float(r["latency_ms"]),
                "timestamp": r["created_at"],
            }
            for r in rows
        ]

    def get_teacher_stats(self, recent_limit: int = 15) -> dict[str, Any]:
        """Aggregate anonymous classroom statistics for the teacher dashboard."""
        safe_recent = max(1, min(int(recent_limit), 50))
        with self._lock:
            summary_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_questions,
                    COALESCE(SUM(found), 0) AS answered_count,
                    COALESCE(SUM(abstained), 0) AS unanswered_count
                FROM qa_history
                """
            ).fetchone()

            by_class_rows = self._conn.execute(
                """
                SELECT class_filter, COUNT(*) AS count
                FROM qa_history
                GROUP BY class_filter
                ORDER BY count DESC, class_filter ASC
                """
            ).fetchall()

            by_lang_rows = self._conn.execute(
                """
                SELECT query_language, COUNT(*) AS count
                FROM qa_history
                GROUP BY query_language
                ORDER BY count DESC
                """
            ).fetchall()

            freq_rows = self._conn.execute(
                """
                SELECT
                    question,
                    COUNT(*) AS ask_count,
                    MAX(found) AS ever_answered,
                    MAX(created_at) AS last_asked_at
                FROM qa_history
                GROUP BY question
                ORDER BY ask_count DESC, last_asked_at DESC
                LIMIT 10
                """
            ).fetchall()

            unanswered_rows = self._conn.execute(
                """
                SELECT
                    question,
                    class_filter,
                    COUNT(*) AS ask_count,
                    MAX(abstention_reason) AS abstention_reason,
                    MAX(created_at) AS last_asked_at
                FROM qa_history
                WHERE abstained = 1
                GROUP BY question, class_filter
                ORDER BY ask_count DESC, last_asked_at DESC
                LIMIT 15
                """
            ).fetchall()

            recent_rows = self._conn.execute(
                """
                SELECT
                    id,
                    question,
                    class_filter,
                    query_language,
                    found,
                    abstained,
                    ocr_review_needed,
                    latency_ms,
                    created_at
                FROM qa_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_recent,),
            ).fetchall()

        return {
            "total_questions": int(summary_row["total_questions"]),
            "answered_count": int(summary_row["answered_count"]),
            "unanswered_count": int(summary_row["unanswered_count"]),
            "questions_by_class": {
                r["class_filter"]: int(r["count"]) for r in by_class_rows
            },
            "questions_by_language": {
                r["query_language"]: int(r["count"]) for r in by_lang_rows
            },
            "most_frequent_questions": [
                {
                    "question": r["question"],
                    "count": int(r["ask_count"]),
                    "answered": bool(r["ever_answered"]),
                    "last_asked_at": r["last_asked_at"],
                }
                for r in freq_rows
            ],
            "unanswered_questions": [
                {
                    "question": r["question"],
                    "class_filter": None if r["class_filter"] == "all" else r["class_filter"],
                    "count": int(r["ask_count"]),
                    "abstention_reason": r["abstention_reason"],
                    "last_asked_at": r["last_asked_at"],
                }
                for r in unanswered_rows
            ],
            "recent_activity": [
                {
                    "id": int(r["id"]),
                    "question": r["question"],
                    "class_filter": None if r["class_filter"] == "all" else r["class_filter"],
                    "query_language": r["query_language"],
                    "found": bool(r["found"]),
                    "abstained": bool(r["abstained"]),
                    "ocr_review_needed": bool(r["ocr_review_needed"]),
                    "latency_ms": float(r["latency_ms"]),
                    "timestamp": r["created_at"],
                }
                for r in recent_rows
            ],
        }
