"""Configuration constants and verified file paths for the Stage 5 backend."""

from __future__ import annotations

import os
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

EXTRACTIVE_TUTOR_DIR = PROJECT_ROOT / "experiments" / "phase4_3_extractive_tutor"
TEXTBOOK_DB_PATH = PROJECT_ROOT / "data" / "retrieval" / "textbook_index.db"

BACKEND_DATA_DIR = BACKEND_DIR / "data"
HISTORY_DB_PATH = Path(
    os.environ.get("TUTOR_HISTORY_DB", str(BACKEND_DATA_DIR / "classroom_history.db"))
)

DEFAULT_HOST = os.environ.get("TUTOR_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("TUTOR_PORT", "8000"))

# Controlled request-queue limits for classroom concurrency safety
MAX_QUEUED_ASK_REQUESTS = int(os.environ.get("TUTOR_MAX_QUEUE", "64"))
ASK_TIMEOUT_SECONDS = float(os.environ.get("TUTOR_ASK_TIMEOUT_SECONDS", "10.0"))

VALID_CLASS_ALIASES = {
    "6": "class6",
    "class6": "class6",
    "7": "class7",
    "class7": "class7",
    "8": "class8",
    "class8": "class8",
}

CLASS_DISPLAY_LABELS = {
    "class6": {"en": "Class 6 Science", "kn": "6ನೇ ತರಗತಿ ವಿಜ್ಞಾನ"},
    "class7": {"en": "Class 7 Science", "kn": "7ನೇ ತರಗತಿ ವಿಜ್ಞಾನ"},
    "class8": {"en": "Class 8 Science", "kn": "8ನೇ ತರಗತಿ ವಿಜ್ಞಾನ"},
}
