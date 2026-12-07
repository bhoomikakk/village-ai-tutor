"""Automated Phase 1 API integration tests for the Stage 5 FastAPI backend."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import TEXTBOOK_DB_PATH


class Stage5BackendPhase1Tests(unittest.TestCase):
    """Verify FastAPI endpoints, SQLite persistence, abstention, and queue safety."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.history_db = Path(self.tmp_dir.name) / "test_history.db"
        self.app = create_app(history_db_path=self.history_db)
        self.client_cm = TestClient(self.app)
        self.client = self.client_cm.__enter__()

    def tearDown(self) -> None:
        self.client_cm.__exit__(None, None, None)
        self.tmp_dir.cleanup()

    def test_health_and_classes(self) -> None:
        """GET /health and GET /classes reflect read-only textbook_index.db."""
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        h_data = h.json()
        self.assertEqual(h_data["status"], "ok")
        self.assertTrue(h_data["textbook_db_ok"])
        self.assertEqual(h_data["indexed_chunks"], 316)
        self.assertEqual(h_data["engine"], "extractive_fts5_only")
        self.assertFalse(h_data["llm_generation_enabled"])
        self.assertIn("queue", h_data)

        c = self.client.get("/classes")
        self.assertEqual(c.status_code, 200)
        c_data = c.json()
        self.assertEqual(c_data["count"], 3)
        codes = [item["class_code"] for item in c_data["classes"]]
        self.assertEqual(codes, ["class6", "class7", "class8"])
        total_chunks = sum(item["chunk_count"] for item in c_data["classes"])
        self.assertEqual(total_chunks, 316)

    def test_ask_multilingual_history_and_teacher_stats(self) -> None:
        """POST /ask handles Kannada, English, Mixed, and Out-of-Scope and logs history."""
        db_mtime_before = TEXTBOOK_DB_PATH.stat().st_mtime_ns

        # 1. Kannada query with class filter "7"
        r1 = self.client.post(
            "/ask",
            json={
                "question": "ಸಸ್ಯಗಳಲ್ಲಿ ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಮತ್ತು ಕ್ಲೋರೋಫಿಲ್‌ ಪಾತ್ರ ಏನು?",
                "class_filter": "7",
            },
        )
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertTrue(d1["found"])
        self.assertFalse(d1["abstained"])
        self.assertEqual(d1["query_language"], "kannada")
        self.assertEqual(d1["class_filter"], "class7")
        self.assertGreaterEqual(len(d1["extracted_sentences"]), 2)
        self.assertGreaterEqual(len(d1["citations"]), 1)
        self.assertIn("ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ", d1["answer_text"])

        # 2. English query (no class filter)
        r2 = self.client.post(
            "/ask",
            json={"question": "What is malleability and brittleness of metals?"},
        )
        self.assertEqual(r2.status_code, 200)
        d2 = r2.json()
        self.assertTrue(d2["found"])
        self.assertFalse(d2["abstained"])
        self.assertEqual(d2["query_language"], "english")
        self.assertIn("ಕುಟ್ಯತೆ", d2["answer_text"])
        self.assertIn("ಬಿಧುರತೆ", d2["answer_text"])

        # 3. Repeat English question to verify frequency aggregation
        r2b = self.client.post(
            "/ask",
            json={"question": "What is malleability and brittleness of metals?"},
        )
        self.assertEqual(r2b.status_code, 200)

        # 4. Mixed-language dual-definition query + OCR flag verification
        r3 = self.client.post(
            "/ask",
            json={"question": "convex mirror ಮತ್ತು concave mirror ಎಂದರೇನು?"},
        )
        self.assertEqual(r3.status_code, 200)
        d3 = r3.json()
        self.assertTrue(d3["found"])
        self.assertEqual(d3["query_language"], "mixed")
        self.assertIn("ಪೀನ ದರ್ಪಣ", d3["answer_text"])
        self.assertIn("ನಿಮ್ನ ದರ್ಪಣ", d3["answer_text"])
        self.assertTrue(d3["ocr_review_needed"])
        self.assertGreaterEqual(d3["ocr_review_count"], 1)

        # 5. Out-of-scope abstention
        r4 = self.client.post(
            "/ask",
            json={"question": "Who won the 2024 IPL cricket championship?"},
        )
        self.assertEqual(r4.status_code, 200)
        d4 = r4.json()
        self.assertFalse(d4["found"])
        self.assertTrue(d4["abstained"])
        self.assertEqual(d4["citations"], [])
        self.assertIn("ಕಂಡುಬಂದಿಲ್ಲ", d4["answer_text"])

        # Confirm textbook DB was untouched
        self.assertEqual(TEXTBOOK_DB_PATH.stat().st_mtime_ns, db_mtime_before)

        # Check GET /history
        hist = self.client.get("/history", params={"limit": 10})
        self.assertEqual(hist.status_code, 200)
        h_data = hist.json()
        self.assertEqual(h_data["count"], 5)
        self.assertEqual(h_data["items"][0]["id"], d4["id"])

        hist_abs = self.client.get("/history", params={"abstained": "true"})
        self.assertEqual(hist_abs.status_code, 200)
        self.assertEqual(hist_abs.json()["count"], 1)

        hist_c7 = self.client.get("/history", params={"class_filter": "7"})
        self.assertEqual(hist_c7.status_code, 200)
        self.assertEqual(hist_c7.json()["count"], 1)

        # Check GET /teacher/stats
        stats = self.client.get("/teacher/stats")
        self.assertEqual(stats.status_code, 200)
        s_data = stats.json()
        self.assertEqual(s_data["total_questions"], 5)
        self.assertEqual(s_data["answered_count"], 4)
        self.assertEqual(s_data["unanswered_count"], 1)
        self.assertEqual(s_data["questions_by_class"]["class7"], 1)
        self.assertEqual(s_data["questions_by_class"]["all"], 4)
        self.assertEqual(s_data["most_frequent_questions"][0]["count"], 2)
        self.assertEqual(len(s_data["unanswered_questions"]), 1)
        self.assertEqual(len(s_data["recent_activity"]), 5)

    def test_validation_and_queue_overload(self) -> None:
        """Invalid inputs return 400/422 and saturated queue returns 503 cleanly."""
        bad_blank = self.client.post("/ask", json={"question": "   "})
        self.assertEqual(bad_blank.status_code, 422)

        bad_cls = self.client.post(
            "/ask",
            json={"question": "What is force?", "class_filter": "9"},
        )
        self.assertEqual(bad_cls.status_code, 400)

        bad_hist_cls = self.client.get("/history", params={"class_filter": "99"})
        self.assertEqual(bad_hist_cls.status_code, 400)

        # Zero queue capacity triggers HTTP 503 overload protection
        with tempfile.TemporaryDirectory() as tmp2:
            full_app = create_app(
                history_db_path=Path(tmp2) / "q_full.db",
                max_queued=0,
            )
            with TestClient(full_app) as qclient:
                overloaded = qclient.post("/ask", json={"question": "What is force?"})
                self.assertEqual(overloaded.status_code, 503)


class Stage5AsyncQueueTests(unittest.IsolatedAsyncioTestCase):
    """Verify simultaneous /ask requests serialize cleanly via controlled queue."""

    async def test_concurrent_ask_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(history_db_path=Path(tmp_dir) / "concurrent.db")
            questions = [
                "What is photosynthesis?",
                "ತಾಯಿಬೇರು ಮತ್ತು ತಂತುಬೇರು ವ್ಯವಸ್ಥೆಯ ನಡುವಿನ ವ್ಯತ್ಯಾಸವೇನು?",
                "convex mirror ಮತ್ತು concave mirror ಎಂದರೇನು?",
                "What is friction force?",
                "Who won the 2024 IPL cricket championship?",
                "ಒತ್ತಡದ ಏಕಮಾನ ಪ್ಯಾಸ್ಕಲ್‌ ಮತ್ತು ನ್ಯೂಟನ್‌ ಎಂದರೇನು?",
                "element, compound ಮತ್ತು mixture ನಡುವಿನ ವ್ಯತ್ಯಾಸ ತಿಳಿಸಿ",
                "What are solute, solvent, and solution?",
            ]
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                    responses = await asyncio.gather(
                        *[ac.post("/ask", json={"question": q}) for q in questions]
                    )
                    self.assertTrue(all(r.status_code == 200 for r in responses))
                    payloads = [r.json() for r in responses]
                    self.assertEqual(sum(1 for p in payloads if p["found"]), 7)
                    self.assertEqual(sum(1 for p in payloads if p["abstained"]), 1)

                    stats_res = await ac.get("/teacher/stats")
                    self.assertEqual(stats_res.status_code, 200)
                    self.assertEqual(stats_res.json()["total_questions"], 8)


if __name__ == "__main__":
    unittest.main()
