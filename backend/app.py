"""FastAPI application for the Stage 5 Offline Kannada Science Tutor."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator

from backend.config import (
    ASK_TIMEOUT_SECONDS,
    HISTORY_DB_PATH,
    MAX_QUEUED_ASK_REQUESTS,
    TEXTBOOK_DB_PATH,
)
from backend.history_store import ClassroomHistoryStore
from backend.tutor_service import (
    TutorQueueFullError,
    TutorService,
    TutorTimeoutError,
    normalize_class_filter,
)


class AskRequest(BaseModel):
    """Student question payload accepted by POST /ask."""

    question: str = Field(..., min_length=1, max_length=500, description="Question in Kannada, English, or mixed script.")
    class_filter: str | None = Field(default=None, description="Optional class filter: 6, 7, 8, class6, class7, class8, or all.")
    max_sentences: int = Field(default=5, ge=2, le=5, description="Maximum verbatim sentences to extract (2-5).")

    @field_validator("question")
    @classmethod
    def validate_non_whitespace_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank or whitespace only.")
        return cleaned


def create_app(
    textbook_db_path: Path | str = TEXTBOOK_DB_PATH,
    history_db_path: Path | str = HISTORY_DB_PATH,
    max_queued: int = MAX_QUEUED_ASK_REQUESTS,
    timeout_seconds: float = ASK_TIMEOUT_SECONDS,
) -> FastAPI:
    """Construct the FastAPI backend instance (configurable for testing)."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        tutor_service = TutorService(
            textbook_db_path=textbook_db_path,
            max_queued=max_queued,
            timeout_seconds=timeout_seconds,
        )
        history_store = ClassroomHistoryStore(db_path=history_db_path)
        fastapi_app.state.tutor_service = tutor_service
        fastapi_app.state.history_store = history_store
        try:
            yield
        finally:
            tutor_service.close()
            history_store.close()

    fastapi_app = FastAPI(
        title="Village AI Tutor - Offline API",
        description="Offline Class 6-8 Kannada Science extractive textbook tutor backed by SQLite FTS5.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @fastapi_app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        """Check server readiness, read-only textbook index status, and queue telemetry."""
        service: TutorService = request.app.state.tutor_service
        info = await anyio.to_thread.run_sync(service.get_health_info)
        return {
            "status": "ok" if info["textbook_db_ok"] else "degraded",
            **info,
            "queue": service.queue_status(),
        }

    @fastapi_app.get("/classes")
    async def list_classes(request: Request) -> dict[str, Any]:
        """List available textbook classes (6, 7, 8) and indexed chapters/chunks."""
        service: TutorService = request.app.state.tutor_service
        classes = await anyio.to_thread.run_sync(service.get_available_classes)
        return {"classes": classes, "count": len(classes)}

    @fastapi_app.post("/ask")
    async def ask_question(payload: AskRequest, request: Request) -> dict[str, Any]:
        """Run the extractive tutor via the controlled queue and record classroom history."""
        try:
            normalized_class = normalize_class_filter(payload.class_filter)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        service: TutorService = request.app.state.tutor_service
        store: ClassroomHistoryStore = request.app.state.history_store

        try:
            tutor_result = await service.ask(
                question=payload.question,
                class_filter=normalized_class,
                max_sentences=payload.max_sentences,
            )
        except TutorQueueFullError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except TutorTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc

        record_meta = await anyio.to_thread.run_sync(store.record_interaction, tutor_result)

        return {
            "id": record_meta["id"],
            "timestamp": record_meta["created_at"],
            "question": payload.question,
            "abstained": record_meta["abstained"],
            **tutor_result,
        }

    @fastapi_app.get("/history")
    async def get_history(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
        class_filter: str | None = Query(default=None),
        abstained: bool | None = Query(default=None),
    ) -> dict[str, Any]:
        """Retrieve recent student questions, verbatim answers, citations, and abstention flags."""
        try:
            normalized_class = normalize_class_filter(class_filter)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        store: ClassroomHistoryStore = request.app.state.history_store
        items = await anyio.to_thread.run_sync(
            store.get_history, limit, normalized_class, abstained
        )
        return {"items": items, "count": len(items)}

    @fastapi_app.get("/teacher/stats")
    async def teacher_stats(
        request: Request,
        recent_limit: int = Query(default=15, ge=1, le=50),
    ) -> dict[str, Any]:
        """Return anonymous classroom statistics for the teacher dashboard."""
        store: ClassroomHistoryStore = request.app.state.history_store
        return await anyio.to_thread.run_sync(store.get_teacher_stats, recent_limit)

    return fastapi_app


app = create_app()
