"""Controlled queue wrapper around the validated Phase 4.4 Extractive Tutor."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any

import anyio

from backend.config import (
    ASK_TIMEOUT_SECONDS,
    CLASS_DISPLAY_LABELS,
    EXTRACTIVE_TUTOR_DIR,
    MAX_QUEUED_ASK_REQUESTS,
    TEXTBOOK_DB_PATH,
    VALID_CLASS_ALIASES,
)

if str(EXTRACTIVE_TUTOR_DIR) not in sys.path:
    sys.path.insert(0, str(EXTRACTIVE_TUTOR_DIR))

from extractive_tutor import ExtractiveTextbookTutor  # noqa: E402


class TutorQueueFullError(RuntimeError):
    """Raised when pending /ask requests reach MAX_QUEUED_ASK_REQUESTS."""


class TutorTimeoutError(TimeoutError):
    """Raised when an /ask request exceeds ASK_TIMEOUT_SECONDS."""


def normalize_class_filter(value: str | None) -> str | None:
    """Normalize '6'/'class6'/'all'/None -> 'class6' or None; raise ValueError if invalid."""
    if value is None:
        return None
    cleaned = value.strip().lower()
    if not cleaned or cleaned == "all":
        return None
    if cleaned not in VALID_CLASS_ALIASES:
        raise ValueError(
            f"Unsupported class filter '{value}'. Choose 6, 7, 8, or omit for all classes."
        )
    return VALID_CLASS_ALIASES[cleaned]


class TutorService:
    """Serializes concurrent student requests safely around ExtractiveTextbookTutor."""

    def __init__(
        self,
        textbook_db_path: Path | str = TEXTBOOK_DB_PATH,
        max_queued: int = MAX_QUEUED_ASK_REQUESTS,
        timeout_seconds: float = ASK_TIMEOUT_SECONDS,
    ) -> None:
        self.textbook_db_path = Path(textbook_db_path)
        if not self.textbook_db_path.exists():
            raise FileNotFoundError(
                f"Textbook database missing at {self.textbook_db_path}"
            )
        self.max_queued = max_queued
        self.timeout_seconds = timeout_seconds
        self._tutor = ExtractiveTextbookTutor(db_path=self.textbook_db_path)
        self._exec_lock = threading.Lock()
        self._async_semaphore = asyncio.Semaphore(1)
        self._active_or_waiting = 0
        self._total_processed = 0

    def close(self) -> None:
        """Close the underlying ExtractiveTextbookTutor connection."""
        with self._exec_lock:
            self._tutor.close()

    def queue_status(self) -> dict[str, int]:
        """Return lightweight queue telemetry."""
        return {
            "active_or_waiting": self._active_or_waiting,
            "max_queue_size": self.max_queued,
            "total_processed": self._total_processed,
        }

    def _connect_readonly_db(self) -> sqlite3.Connection:
        """Open textbook DB in strict read-only URI mode for metadata checks."""
        uri = f"{self.textbook_db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def get_health_info(self) -> dict[str, Any]:
        """Inspect textbook database health without mutating anything."""
        conn = self._connect_readonly_db()
        try:
            row = conn.execute("SELECT COUNT(*) AS chunk_count FROM chunks").fetchone()
            chunk_count = int(row["chunk_count"])
        finally:
            conn.close()
        return {
            "textbook_db_ok": chunk_count > 0,
            "indexed_chunks": chunk_count,
            "engine": "extractive_fts5_only",
            "llm_generation_enabled": False,
        }

    def get_available_classes(self) -> list[dict[str, Any]]:
        """Query available classes, textbooks, chapters, and chunk counts from SQLite."""
        conn = self._connect_readonly_db()
        try:
            rows = conn.execute(
                """
                SELECT
                    class,
                    COUNT(*) AS chunk_count,
                    COUNT(DISTINCT chapter) AS chapter_count,
                    GROUP_CONCAT(DISTINCT textbook) AS textbooks_csv
                FROM chunks
                GROUP BY class
                ORDER BY class ASC
                """
            ).fetchall()
        finally:
            conn.close()

        classes: list[dict[str, Any]] = []
        for r in rows:
            code = str(r["class"])
            labels = CLASS_DISPLAY_LABELS.get(code, {"en": code, "kn": code})
            textbooks = sorted(
                t.strip() for t in str(r["textbooks_csv"] or "").split(",") if t.strip()
            )
            classes.append(
                {
                    "class_code": code,
                    "class_number": int(code.replace("class", "")) if code.startswith("class") else None,
                    "label_en": labels["en"],
                    "label_kn": labels["kn"],
                    "subject": "Science",
                    "textbooks": textbooks,
                    "chapter_count": int(r["chapter_count"]),
                    "chunk_count": int(r["chunk_count"]),
                }
            )
        return classes

    def _run_tutor_sync(
        self,
        question: str,
        class_filter: str | None,
        max_sentences: int,
    ) -> dict[str, Any]:
        """Execute ExtractiveTextbookTutor under a thread lock."""
        with self._exec_lock:
            return self._tutor.answer_question(
                query=question,
                class_filter=class_filter,
                max_sentences=max_sentences,
            )

    async def ask(
        self,
        question: str,
        class_filter: str | None = None,
        max_sentences: int = 5,
    ) -> dict[str, Any]:
        """Queue and execute one student question safely with timeout protection."""
        if self._active_or_waiting >= self.max_queued:
            raise TutorQueueFullError(
                f"Classroom request queue is busy ({self._active_or_waiting}/{self.max_queued}). Please retry shortly."
            )

        self._active_or_waiting += 1
        try:
            async def _queued_run() -> dict[str, Any]:
                async with self._async_semaphore:
                    return await anyio.to_thread.run_sync(
                        self._run_tutor_sync,
                        question,
                        class_filter,
                        max_sentences,
                    )

            result = await asyncio.wait_for(_queued_run(), timeout=self.timeout_seconds)
            self._total_processed += 1
            return result
        except asyncio.TimeoutError as exc:
            raise TutorTimeoutError(
                f"Request exceeded {self.timeout_seconds}s timeout while waiting in tutor queue."
            ) from exc
        finally:
            self._active_or_waiting -= 1
