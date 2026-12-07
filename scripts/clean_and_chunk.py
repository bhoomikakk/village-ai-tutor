#!/usr/bin/env python3
"""Stage 2: Text cleaning and sentence-aware chunking for Kannada Science textbooks.

Reads page-level OCR JSONL files from data/ocr/ (read-only), classifies every
page, removes repeated headers/footers and OCR border debris without losing
scientific terminology, equations, measurements, activities, or questions,
detects chapters conservatively (flagging uncertain cases instead of guessing),
and groups consecutive pages within the same chapter into ~300-500 word chunks.

Outputs are written separately to data/processed/ and can be re-run safely
without duplicating chunks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OCR_DIR = PROJECT_ROOT / "data" / "ocr"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PIPELINE_VERSION = "1.0.0"

TARGET_MIN_WORDS = 300
TARGET_MAX_WORDS = 500
TINY_TAIL_THRESHOLD = 120

# Known chapter catalogs per textbook (verified from each book's Table of Contents).
BOOK_CHAPTERS: dict[str, list[dict[str, object]]] = {
    "6th_kannada_science_part_1": [
        {"num": 1, "title": "ವಿಜ್ಞಾನದ ಅದ್ಭುತ ಪ್ರಪಂಚ", "keywords": ["ಕುತೂಹಲ", "ವಿಜ್ಞಾನದ", "ಅದ್ಭುತ", "ಪ್ರಪಂಚ"]},
        {"num": 2, "title": "ಜೀವಜಗತ್ತಿನಲ್ಲಿ ವೈವಿಧ್ಯತೆ", "keywords": ["ಜೀವಜಗತ್ತಿನಲ್ಲಿ", "ವೈವಿಧ್ಯತೆ", "ವೃಕ್ಷಗಳು"]},
        {"num": 3, "title": "ಮನದುಂಬಿದ ಊಟ : ಸ್ವಸ್ಥ ಶರೀರಕ್ಕೆ ಸೋಪಾನ", "keywords": ["ಮನದುಂಬಿದ", "ಊಟ", "ಸ್ವಸ್ಥ", "ಆರೋಗ್ಯವಂತರು"]},
        {"num": 4, "title": "ಕಾಂತಗಳ ಅನ್ವೇಷಣೆ", "keywords": ["ಕಾಂತಗಳ", "ಅನ್ವೇಷಣೆ", "ಕಾಂತ", "ಮಸಾಲೆ"]},
        {"num": 5, "title": "ಉದ್ದದ ಅಳತೆ ಮತ್ತು ಚಲನೆ", "keywords": ["ಉದ್ದದ", "ಅಳತೆ", "ಚಲನೆ"]},
        {"num": 6, "title": "ನಮ್ಮ ಸುತ್ತಲಿನ ಸಾಮಗ್ರಿಗಳು", "keywords": ["ಸುತ್ತಲಿನ", "ಸಾಮಗ್ರಿಗಳು", "ಮೂಸೆ"]},
    ],
    "6th_kannada_science_part_2": [
        {"num": 7, "title": "ತಾಪ ಮತ್ತು ಅದರ ಮಾಪನ", "keywords": ["ತಾಪ", "ಮಾಪನ", "ಅಳೆಯುವುದಕ್ಕಿಂತ"]},
        {"num": 8, "title": "ನೀರಿನ ಸ್ಥಿತಿಗಳ ಮೂಲಕ ಒಂದು ಪಯಣ", "keywords": ["ನೀರಿನ", "ಸ್ಥಿತಿಗಳ", "ಪಯಣ", "ಮಳೆ"]},
        {"num": 9, "title": "ದೈನಂದಿನ ಜೀವನದಲ್ಲಿ ಬೇರ್ಪಡಿಸುವಿಕೆಯ ವಿಧಾನಗಳು", "keywords": ["ದೈನಂದಿನ", "ಬೇರ್ಪಡಿಸುವಿಕೆಯ", "ವಿಧಾನಗಳು"]},
        {"num": 10, "title": "ಜೀವಿಗಳು: ಅವುಗಳ ಗುಣಗಳ ಅನ್ವೇಷಣೆ", "keywords": ["ಜೀವಿಗಳು", "ಗುಣಗಳ", "ಅವಧಿ", "ಆಯುಷ್"]},
        {"num": 11, "title": "ನಿಸರ್ಗದ ಸಂಪತ್ತು", "keywords": ["ನಿಸರ್ಗದ", "ಸಂಪತ್ತು", "ರಜಾ"]},
        {"num": 12, "title": "ಭೂಮಿಯಿಂದ ಆಚೆಗೆ", "keywords": ["ಭೂಮಿಯಿಂದ", "ಆಚೆಗೆ", "ನುಬ್ರಾ", "ಲಡಾಖ್"]},
    ],
    "7th_kannada_science_part_1": [
        {"num": 1, "title": "ನಿರಂತರವಾಗಿ ಬದಲಾಗುತ್ತಿರುವ ವಿಜ್ಞಾನದ ಜಗತ್ತು", "keywords": ["ನಿರಂತರವಾಗಿ", "ಬದಲಾಗುತ್ತಿರುವ", "ವಿಜ್ಞಾನದ", "ಜಗತ್ತು"]},
        {"num": 2, "title": "ವಸ್ತುಗಳ ಅನ್ವೇಷಣೆ: ಆಮ್ಲೀಯ, ಪ್ರತ್ಯಾಮ್ಲೀಯ ಮತ್ತು ತಟಸ್ಥ", "keywords": ["ವಸ್ತುಗಳ", "ಅನ್ವೇಷಣೆ", "ಆಮ್ಲೀಯ", "ತಟಸ್ಥ"]},
        {"num": 3, "title": "ವಿದ್ಯುಚ್ಛಕ್ತಿ: ಮಂಡಲಗಳು ಮತ್ತು ಅದರ ಘಟಕಗಳು", "keywords": ["ವಿದ್ಯುಚ್ಛಕ್ತಿ", "ಮಂಡಲಗಳು", "ಭಾಕ್ರಾನಂಗಲ್"]},
        {"num": 4, "title": "ಲೋಹಗಳು ಮತ್ತು ಅಲೋಹಗಳ ಜಗತ್ತು", "keywords": ["ಲೋಹಗಳು", "ಅಲೋಹಗಳ", "ಜಗತ್ತು"]},
        {"num": 5, "title": "ನಮ್ಮ ಸುತ್ತಲಿನ ಬದಲಾವಣೆಗಳು: ಭೌತ ಮತ್ತು ರಾಸಾಯನಿಕ", "keywords": ["ಸುತ್ತಲಿನ", "ಬದಲಾವಣೆಗಳು", "ಭೌತ", "ರಾಸಾಯನಿಕ"]},
        {"num": 6, "title": "ಹದಿಹರೆಯ: ಬೆಳವಣಿಗೆ ಮತ್ತು ಬದಲಾವಣೆಯ ಒಂದು ಹಂತ", "keywords": ["ಹದಿಹರೆಯ", "ಬೆಳವಣಿಗೆ", "ಬದಲಾವಣೆಯ"]},
    ],
    "7th_kannada_science_part_2": [
        {"num": 7, "title": "ನಿಸರ್ಗದಲ್ಲಿ ಉಷ್ಣ ವರ್ಗಾವಣೆ", "keywords": ["ನಿಸರ್ಗದಲ್ಲಿ", "ಉಷ್ಣ", "ವರ್ಗಾವಣೆ"]},
        {"num": 8, "title": "ಕಾಲ ಮತ್ತು ಚಲನೆಯ ಅಳತೆ", "keywords": ["ಕಾಲ", "ಚಲನೆಯ", "ಅಳತೆ"]},
        {"num": 9, "title": "ಪ್ರಾಣಿಗಳಲ್ಲಿ ಜೀವ ಕ್ರಿಯೆಗಳು", "keywords": ["ಪ್ರಾಣಿಗಳಲ್ಲಿ", "ಜೀವ", "ಕ್ರಿಯೆಗಳು"]},
        {"num": 10, "title": "ಸಸ್ಯಗಳಲ್ಲಿ ಜೀವ ಕ್ರಿಯೆಗಳು", "keywords": ["ಸಸ್ಯಗಳಲ್ಲಿ", "ಜೀವ", "ಕ್ರಿಯೆಗಳು"]},
        {"num": 11, "title": "ಬೆಳಕು: ನೆರಳುಗಳು ಮತ್ತು ಪ್ರತಿಫಲನಗಳು", "keywords": ["ಬೆಳಕು", "ನೆರಳುಗಳು", "ಪ್ರತಿಫಲನಗಳು"]},
        {"num": 12, "title": "ಭೂಮಿ, ಚಂದ್ರ ಮತ್ತು ಸೂರ್ಯ", "keywords": ["ಭೂಮಿ", "ಚಂದ್ರ", "ಸೂರ್ಯ", "ಕನ್ಯಾಕುಮಾರಿ"]},
    ],
    "8th_kannada_science_part_1": [
        {"num": 1, "title": "ವಿಜ್ಞಾನದ ಸಂಶೋಧಕ ಜಗತ್ತನ್ನು ಅನ್ವೇಷಿಸುವುದು", "keywords": ["ಸಂಶೋಧಕ", "ಜಗತ್ತನ್ನು", "ಅನ್ವೇಷಿಸುವುದು"]},
        {"num": 2, "title": "ಅಗೋಚರ ಜೀವ ಜಗತ್ತು: ನಮ್ಮ ಬರಿಗಣ್ಣಿನ ಆಚೆ", "keywords": ["ಅಗೋಚರ", "ಜೀವ", "ಬರಿಗಣ್ಣಿನ"]},
        {"num": 3, "title": "ಆರೋಗ್ಯ: ಅನನ್ಯ ನಿಧಿ", "keywords": ["ಆರೋಗ್ಯ", "ಅನನ್ಯ", "ನಿಧಿ"]},
        {"num": 4, "title": "ವಿದ್ಯುಚ್ಛಕ್ತಿ: ಕಾಂತೀಯ ಮತ್ತು ಉಷ್ಣದ ಪರಿಣಾಮಗಳು", "keywords": ["ವಿದ್ಯುಚ್ಛಕ್ತಿ", "ಕಾಂತೀಯ", "ಉಷ್ಣದ"]},
        {"num": 5, "title": "ಬಲಗಳನ್ನು ಅನ್ವೇಷಿಸುವುದು", "keywords": ["ಬಲಗಳನ್ನು", "ಅನ್ವೇಷಿಸುವುದು", "ಏರುಹಾದಿಯಲ್ಲಿ"]},
        {"num": 6, "title": "ಒತ್ತಡ, ಮಾರುತಗಳು, ಬಿರುಗಾಳಿಗಳು ಮತ್ತು ಚಂಡಮಾರುತಗಳು", "keywords": ["ಒತ್ತಡ", "ಮಾರುತಗಳು", "ಬಿರುಗಾಳಿಗಳು", "ಚಂಡಮಾರುತಗಳು"]},
        {"num": 7, "title": "ದ್ರವ್ಯದ ಕಣಗಳ ಸ್ವಭಾವ", "keywords": ["ದ್ರವ್ಯದ", "ಕಣಗಳ", "ಸ್ವಭಾವ"]},
    ],
    "8th_kannada_science_part_2": [
        {"num": 8, "title": "ದ್ರವ್ಯದ ಸ್ವಭಾವ: ಧಾತುಗಳು, ಸಂಯುಕ್ತಗಳು ಮತ್ತು ಮಿಶ್ರಣಗಳು", "keywords": ["ಧಾತುಗಳು", "ಸಂಯುಕ್ತಗಳು", "ಮಿಶ್ರಣಗಳು"]},
        {"num": 9, "title": "ದ್ರಾವ್ಯ, ದ್ರಾವಕ ಮತ್ತು ದ್ರಾವಣಗಳ ಅದ್ಭುತ ಜಗತ್ತು", "keywords": ["ದ್ರಾವ್ಯ", "ದ್ರಾವಕ", "ದ್ರಾವಣಗಳ"]},
        {"num": 10, "title": "ಬೆಳಕು - ದರ್ಪಣಗಳು ಮತ್ತು ಮಸೂರಗಳು", "keywords": ["ಬೆಳಕು", "ದರ್ಪಣಗಳು", "ಮಸೂರಗಳು"]},
        {"num": 11, "title": "ಬಾನಂಗಳದ ಗಡಿಯಾರ", "keywords": ["ಬಾನಂಗಳದ", "ಗಡಿಯಾರ"]},
        {"num": 12, "title": "ನಿಸರ್ಗ ಸಾಮರಸ್ಯದಿಂದ ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ", "keywords": ["ನಿಸರ್ಗ", "ಸಾಮರಸ್ಯದಿಂದ", "ಕಾರಿಡಾರ್"]},
        {"num": 13, "title": "ನಮ್ಮ ಮನೆ: ಭೂಮಿ, ಜೀವಸಂಕುಲಗಳನ್ನು ಪೋಷಿಸುವ ಅನನ್ಯ ಗ್ರಹ", "keywords": ["ನಮ್ಮ", "ಮನೆ", "ಭೂಮಿ", "ಗ್ರಹ"]},
    ],
}

SCIENCE_PROTECT_WORDS = (
    "ಚಟುವಟಿಕೆ",
    "ಚಿತ್ರ",
    "ಕೋಷ್ಟಕ",
    "ಪ್ರಶ್ನೆ",
    "ವಿಜ್ಞಾನ",
    "ಅಧ್ಯಾಯ",
    "ಪ್ರಯೋಗ",
    "ಉದಾಹರಣೆ",
    "ಕಾರಣ",
    "ತಾಪ",
    "ದ್ರವ",
    "ಅನಿಲ",
    "ಘನ",
    "ಸಸ್ಯ",
    "ಪ್ರಾಣಿ",
    "ವಿದ್ಯುತ್",
    "ಬೆಳಕು",
    "ಬಲ",
    "ಅಣು",
    "ಧಾತು",
    "ಭೂಮಿ",
)

ENGLISH_BACK_MARKERS = (
    "€೦75",
    "€07/5",
    "€0135",
    "500೩",
    "50202",
    "1610 ೦16",
    "610 ೮೦೧",
    "ಣ್ಜ್ರ",
    "ಣು ೮",
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_kannada_char(ch: str) -> bool:
    """Return True if a character falls in the Unicode Kannada block."""
    return 0x0C80 <= ord(ch) <= 0x0CFF


def compute_text_metrics(text: str) -> dict[str, float | int]:
    """Compute character count, word count, Kannada ratio, and Kannada word count."""
    non_ws_chars = [c for c in text if not c.isspace()]
    kan_chars = sum(1 for c in non_ws_chars if is_kannada_char(c))
    ratio = (kan_chars / len(non_ws_chars)) if non_ws_chars else 0.0
    kan_words = sum(1 for w in text.split() if any(is_kannada_char(c) for c in w))
    return {
        "non_ws_chars": len(non_ws_chars),
        "kan_chars": kan_chars,
        "kan_ratio": round(ratio, 4),
        "word_count": len(text.split()),
        "kan_words": kan_words,
    }


def save_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON atomically via a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def save_text_atomic(path: Path, content: str) -> None:
    """Write UTF-8 text atomically via a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def find_toc_page(records: list[dict]) -> int | None:
    """Locate the Table of Contents page near the beginning of a textbook."""
    for rec in records[:25]:
        text = rec.get("text", "")
        page = int(rec["page"])
        if page == 1:
            continue
        if "ಪರಿವಿಡಿ" in text or ("ಅಧ್ಯಾಯಗಳ ಹೆಸರು" in text and "ಪುಟಸಂಖ್ಯೆ" in text):
            return page
    return None


def has_science_signal(text: str) -> bool:
    """Return True if text contains clear Kannada science lesson markers."""
    return any(word in text for word in SCIENCE_PROTECT_WORDS)


def classify_page(
    rec: dict,
    toc_page: int | None,
    total_pages: int,
) -> dict[str, object]:
    """Classify a single OCR page before deciding whether to keep or skip it.

    Never discards a page solely for having kannada_ratio < 0.45: pages inside
    the lesson body with low Kannada ratio are preserved and flagged for manual
    review unless they clearly match non-lesson back-cover material.
    """
    page_num = int(rec["page"])
    text = rec.get("text", "")
    metrics = compute_text_metrics(text)
    kan_ratio = float(metrics["kan_ratio"])
    non_ws = int(metrics["non_ws_chars"])
    kan_words = int(metrics["kan_words"])

    # 1. Cover page
    if page_num == 1:
        return {
            "action": "skip",
            "category": "cover_page",
            "reason": "Textbook cover page (page 1)",
            "manual_review": False,
            **metrics,
        }

    # 2. Table of Contents
    if toc_page is not None and page_num == toc_page:
        return {
            "action": "skip",
            "category": "table_of_contents",
            "reason": "Table of contents (ಪರಿವಿಡಿ / chapter index)",
            "manual_review": False,
            **metrics,
        }

    # 3. Preliminary pages strictly before Table of Contents
    if toc_page is not None and page_num < toc_page:
        if kan_ratio < 0.45:
            return {
                "action": "skip",
                "category": "prelim_english_garbled",
                "reason": (
                    f"Preliminary page before TOC (page {page_num} < {toc_page}) "
                    f"with English/committee OCR text (kan_ratio={kan_ratio:.2f})"
                ),
                "manual_review": False,
                **metrics,
            }
        return {
            "action": "skip",
            "category": "prelim_kannada_admin",
            "reason": (
                f"Preliminary Kannada foreword/committee/about-book page "
                f"before TOC (page {page_num} < {toc_page})"
            ),
            "manual_review": False,
            **metrics,
        }

    # 4. Empty or near-empty page
    if non_ws < 15 and kan_words < 2:
        return {
            "action": "skip",
            "category": "empty_or_near_empty",
            "reason": f"Near-empty page ({non_ws} non-whitespace chars, {kan_words} Kannada words)",
            "manual_review": False,
            **metrics,
        }

    # 5. Back-matter non-lesson pages (Constitution / Cyber Safety posters at end)
    is_near_end = page_num >= max(1, total_pages - 4)
    has_back_marker = any(marker in text for marker in ENGLISH_BACK_MARKERS)
    if is_near_end and kan_ratio < 0.45 and (has_back_marker or not has_science_signal(text)):
        return {
            "action": "skip",
            "category": "back_matter_non_lesson",
            "reason": (
                f"End-of-book non-lesson back matter (Constitution / Cyber Safety poster, "
                f"kan_ratio={kan_ratio:.2f})"
            ),
            "manual_review": False,
            **metrics,
        }

    # 6. Low-Kannada page inside lesson body -> PRESERVE and flag for manual review
    if kan_ratio < 0.45:
        return {
            "action": "keep",
            "category": "low_kannada_preserved_for_review",
            "reason": (
                f"Low Kannada ratio ({kan_ratio:.2f}) inside lesson range; "
                "preserved for manual review instead of discarding"
            ),
            "manual_review": True,
            **metrics,
        }

    # 7. Very short lesson page (< 25 words) or mixed graphic page (< 0.70 kan_ratio) -> keep & flag
    if int(metrics["word_count"]) < 25 or kan_ratio < 0.70:
        return {
            "action": "keep",
            "category": "science_content_short_or_mixed",
            "reason": (
                f"Short or diagram/English-mixed lesson page "
                f"(words={metrics['word_count']}, kan_ratio={kan_ratio:.2f}); kept and flagged"
            ),
            "manual_review": True,
            **metrics,
        }

    return {
        "action": "keep",
        "category": "science_content",
        "reason": "Clean Kannada science lesson page",
        "manual_review": False,
        **metrics,
    }


def is_class7_running_header(line: str) -> bool:
    """Match Class 7 repeated top running header variants only."""
    if len(line) > 70:
        return False
    has_grade = "7ನೇ ತರಗತಿ" in line
    has_book_word = any(
        w in line for w in ("ಕುತೂಹಲ", "ಪಠ್ಯಪುಸ್ತಕ", "ತ್ಯಪುಸ್ತಕ", "ಪುಸ್ತಕ", "ಠ್ರಪುಸಕ", "ಪುಸಕ", "ವಿಜ್ಞಾನ ಪ")
    )
    return has_grade and has_book_word


def is_class8_running_banner(line: str, at_top: bool, at_bottom: bool) -> bool:
    """Match Class 8 repeated top chapter banners and bottom book footers."""
    if at_top and len(line) <= 130:
        if re.search(r"(?:ಅಧ್ಯಾಯ|ಅನ್ಯಾಯ|\*ರ್ಕಾಯ)\s*\d+\s*[:;]?", line) and any(
            sym in line for sym in ("[", "]", "|", "999", "000", "111", "₹", "ಊ(", "ಗ್ಗ")
        ):
            return True
    if at_bottom and len(line) <= 95:
        if "ಕುತೂಹಲ" in line and "8ನೇ ತರಗತಿ" in line:
            return True
        if line.startswith("ಪ್ರಶ್ನೆಗಳನ್ನು ರೂಪಿಸಿ") and len(line) <= 30:
            return True
        if "೫ಗಬಾ" in line or "೫ಗರಾ" in line:
            return True
    return False


def is_pure_noise_line(line: str, at_edge: bool) -> bool:
    """Identify isolated border symbols or tiny stray OCR artifacts safely.

    Never removes lines containing science terms, measurements, numbered list
    items, or sentences.
    """
    stripped = line.strip()
    if not stripped:
        return True

    # Never touch anything with science signal or sentence punctuation
    if has_science_signal(stripped):
        return False
    if re.search(r"^\s*\d+[\.\)]\s+\S+", stripped):
        return False

    # Pure punctuation / pipe / border lines (no Kannada or multi-char alphanumeric word)
    has_kan = any(is_kannada_char(c) for c in stripped)
    has_alpha_word = bool(re.search(r"[A-Za-z0-9]{2,}", stripped))
    if not has_kan and not has_alpha_word:
        return True

    # Known Class 6 isolated footer noise only at bottom/top edges
    if at_edge and stripped in {"ವಿಜ್ಞಾನ", "ಎಡದ", "ಪಾ ಹ", "|೯|", "|| |", "| |"}:
        return True

    # Isolated 1-2 char Kannada syllable debris at top/bottom edge (e.g. 'ಸ್ಸ', 'ಸ', 'ವು')
    if at_edge and len(stripped) <= 2 and not re.match(r"^\d+$", stripped):
        return True

    return False


def clean_page_text(raw_text: str, class_label: str) -> tuple[str, list[str]]:
    """Clean repeated headers/footers and OCR debris while keeping all lesson content."""
    lines = [ln.rstrip() for ln in raw_text.replace("\r\n", "\n").splitlines()]
    non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
    if not non_empty_indices:
        return "", []

    top_cutoff = non_empty_indices[min(3, len(non_empty_indices) - 1)]
    bot_cutoff = non_empty_indices[max(0, len(non_empty_indices) - 4)]

    kept_lines: list[str] = []
    removed_notes: list[str] = []

    for idx, line in enumerate(lines):
        s = line.strip()
        if not s:
            kept_lines.append("")
            continue

        at_top = idx <= top_cutoff
        at_bottom = idx >= bot_cutoff
        at_edge = at_top or at_bottom

        if class_label == "class7" and at_edge and is_class7_running_header(s):
            removed_notes.append(f"header/footer: {s[:50]}")
            continue

        if class_label == "class8" and is_class8_running_banner(s, at_top=at_top, at_bottom=at_bottom):
            removed_notes.append(f"banner/footer: {s[:50]}")
            continue

        if is_pure_noise_line(s, at_edge=at_edge):
            removed_notes.append(f"noise: {s[:40]}")
            continue

        # Clean excessive internal spaces while preserving Kannada ZWNJ (\u200c)
        normalized = re.sub(r"[ \t\u00a0]+", " ", s).strip()
        kept_lines.append(normalized)

    # Collapse 3+ consecutive newlines down to 2 (paragraph break)
    joined = "\n".join(kept_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return joined, removed_notes


def detect_page_chapter(
    raw_text: str,
    book_slug: str,
    current_idx: int | None,
    is_first_content_page: bool = False,
) -> tuple[int | None, str, str | None]:
    """Detect the chapter index sequentially using text signals without jumping.

    Only advances from chapter k to chapter k+1 when header, section numbering,
    or title keywords in the top lines support chapter k+1 (ignoring inline
    cross-references to other chapters). Flags uncertain cases instead of
    jumping blindly.
    """
    chapters = BOOK_CHAPTERS.get(book_slug, [])
    if not chapters:
        return None, "uncertain", "No chapter catalog defined for this textbook"

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    # Ignore inline cross-reference lines like "...ಅಧ್ಯಾಯದಲ್ಲಿ..." or "6ನೇ ತರಗತಿ..."
    opener_lines = [
        ln
        for ln in lines[:6]
        if "ಅಧ್ಯಾಯದಲ್ಲಿ" not in ln and "ಅಧ್ಯಾಯವನ್ನು" not in ln and "ತರಗತಿ" not in ln
    ]
    top_block = "\n".join(opener_lines)
    full_head = "\n".join(lines[:18])

    scores: dict[int, int] = {}

    def add_score(idx: int, pts: int) -> None:
        scores[idx] = scores.get(idx, 0) + pts

    # Signal 1: Explicit chapter number in top running header / title lines
    for m in re.finditer(r"(?:ಅಧ್ಯಾಯ|ಅನ್ಯಾಯ|\*ರ್ಕಾಯ)\s*(\d+)", top_block):
        ch_num = int(m.group(1))
        for idx, ch in enumerate(chapters):
            if ch["num"] == ch_num:
                add_score(idx, 6)

    # Signal 2: Chapter title keyword match in top opener lines (excluding cross-references)
    for idx, ch in enumerate(chapters):
        hits = sum(1 for kw in ch["keywords"] if kw in top_block)  # type: ignore[arg-type]
        if hits >= 2:
            add_score(idx, 4 + hits)

    # Signal 3: Section/activity/figure numbering (e.g., 9.1.1, ಚಟುವಟಿಕೆ 9.1, ಚಿತ್ರ 9.2)
    section_nums: set[int] = set()
    for m in re.finditer(r"(?:ಚಟುವಟಿಕೆ|ಚಿತ್ರ|ಕೋಷ್ಟಕ)\s*(\d+)\.\d+", full_head):
        section_nums.add(int(m.group(1)))
    for m in re.finditer(r"(?m)^\s*(\d+)\.\d+(?:\.\d+)?\b", full_head):
        section_nums.add(int(m.group(1)))
    for ch_num in section_nums:
        for idx, ch in enumerate(chapters):
            if ch["num"] == ch_num:
                add_score(idx, 6)

    # First content page immediately after Table of Contents starts the first chapter
    if current_idx is None:
        if 0 in scores or is_first_content_page:
            conf = "high" if 0 in scores else "uncertain"
            warn = None if 0 in scores else (
                f"Assigned first content page to Chapter {chapters[0]['num']} "
                "(no explicit chapter/section marker on page)"
            )
            return 0, conf, warn
        return None, "uncertain", "Could not detect initial chapter on page; left unassigned"

    # Strictly sequential check: only advance to next_idx = current_idx + 1
    next_idx = current_idx + 1
    if next_idx < len(chapters):
        cur_ch_num = int(chapters[current_idx]["num"])  # type: ignore[arg-type]
        next_ch_num = int(chapters[next_idx]["num"])  # type: ignore[arg-type]
        next_score = scores.get(next_idx, 0)
        cur_score = scores.get(current_idx, 0)
        # Do not advance if page explicitly prints a section number for the current chapter
        if cur_ch_num in section_nums and next_ch_num not in section_nums:
            return current_idx, "inherited", None
        if next_score >= 4 and next_score > cur_score:
            return next_idx, "high", None

    return current_idx, "inherited", None


def split_into_sentences_and_paragraphs(text: str) -> list[str]:
    """Split cleaned Kannada page text into sentence/line units preserving paragraphs."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        # Merge soft line-breaks inside a paragraph while keeping bullet/numbered lines intact
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        merged_lines: list[str] = []
        buf = ""
        for ln in lines:
            is_item = bool(re.match(r"^(\*|-|\d+[\.\)]|\([ಎಬಿಡಿಕ]\))", ln))
            if is_item and buf:
                merged_lines.append(buf)
                buf = ln
            elif buf:
                buf = f"{buf} {ln}"
            else:
                buf = ln
        if buf:
            merged_lines.append(buf)

        for block in merged_lines:
            # Split long blocks on Kannada/English sentence boundaries without breaking abbreviations/decimals
            parts = re.split(r"(?<=[?!।])\s+|(?<=[^\d\s]\.)\s+", block)
            for part in parts:
                p_clean = part.strip()
                if p_clean:
                    units.append(p_clean)
    return units


def chunk_chapter_pages(
    chapter_pages: list[dict],
    meta: dict[str, str],
    chapter_label: str,
    chapter_slug: str,
) -> list[dict]:
    """Group consecutive pages of one chapter into 300-500 word sentence-safe chunks."""
    # Flatten units while keeping exact source PDF page number for every unit
    unit_stream: list[tuple[int, str]] = []
    for page_rec in chapter_pages:
        p_num = int(page_rec["page"])
        for unit in split_into_sentences_and_paragraphs(str(page_rec["clean_text"])):
            unit_stream.append((p_num, unit))

    if not unit_stream:
        return []

    raw_chunks: list[tuple[list[int], list[str]]] = []
    cur_pages: list[int] = []
    cur_units: list[str] = []
    cur_words = 0

    for p_num, unit in unit_stream:
        u_words = len(unit.split())
        if cur_units and (cur_words + u_words > TARGET_MAX_WORDS or (cur_words >= TARGET_MIN_WORDS and cur_words + u_words > 420)):
            raw_chunks.append((sorted(set(cur_pages)), cur_units))
            cur_pages = []
            cur_units = []
            cur_words = 0

        cur_pages.append(p_num)
        cur_units.append(unit)
        cur_words += u_words

    if cur_units:
        # Merge very small trailing chunk (<120 words) into previous chunk if combined size stays reasonable
        if raw_chunks and cur_words < TINY_TAIL_THRESHOLD:
            prev_pages, prev_units = raw_chunks[-1]
            prev_words = sum(len(u.split()) for u in prev_units)
            if prev_words + cur_words <= 620:
                raw_chunks[-1] = (sorted(set(prev_pages + cur_pages)), prev_units + cur_units)
            else:
                raw_chunks.append((sorted(set(cur_pages)), cur_units))
        else:
            raw_chunks.append((sorted(set(cur_pages)), cur_units))

    chunks: list[dict] = []
    for idx, (pages_list, units) in enumerate(raw_chunks, start=1):
        chunk_text = "\n".join(units).strip()
        word_count = len(chunk_text.split())
        chunk_id = f"{meta['class']}_part{meta['part']}_{chapter_slug}_{idx:03d}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "class": meta["class"],
                "subject": "Science",
                "textbook": meta["textbook"],
                "part": meta["part"],
                "chapter": chapter_label,
                "page_numbers": pages_list,
                "page_start": pages_list[0],
                "page_end": pages_list[-1],
                "word_count": word_count,
                "char_count": len(chunk_text),
                "text": chunk_text,
            }
        )
    return chunks


def format_readable_chunks(chunks: list[dict], textbook_name: str) -> str:
    """Format cleaned chunks into a readable UTF-8 text document."""
    blocks: list[str] = []
    for ch in chunks:
        pages_str = ", ".join(str(p) for p in ch["page_numbers"])
        header = (
            f"{'=' * 80}\n"
            f"Chunk ID : {ch['chunk_id']}\n"
            f"Textbook : {textbook_name} ({ch['class']}, Part {ch['part']})\n"
            f"Chapter  : {ch['chapter']}\n"
            f"PDF Pages: {pages_str} | Words: {ch['word_count']}\n"
            f"{'=' * 80}"
        )
        blocks.append(f"{header}\n{ch['text']}\n")
    return "\n".join(blocks)


def find_ocr_jsonl_files(ocr_dir: Path) -> list[Path]:
    """Find the six textbook OCR JSONL files under data/ocr/."""
    files: list[Path] = []
    if not ocr_dir.exists():
        return files
    for subdir in sorted(ocr_dir.iterdir()):
        if not subdir.is_dir():
            continue
        candidate = subdir / f"{subdir.name}.jsonl"
        if candidate.exists():
            files.append(candidate)
    return files


def process_single_book(
    jsonl_path: Path,
    processed_dir: Path,
    force: bool,
) -> dict:
    """Clean, classify, detect chapters, and chunk one textbook JSONL."""
    book_slug = jsonl_path.parent.name
    books_dir = processed_dir / "books"
    book_chunks_jsonl = processed_dir / f"{book_slug}_chunks.jsonl"
    book_clean_txt = processed_dir / f"{book_slug}_clean.txt"
    book_summary_json = books_dir / f"{book_slug}_summary.json"

    stat = jsonl_path.stat()
    fingerprint = {
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "pipeline_version": PIPELINE_VERSION,
    }

    if (
        not force
        and book_summary_json.exists()
        and book_chunks_jsonl.exists()
        and book_clean_txt.exists()
    ):
        try:
            existing = json.loads(book_summary_json.read_text(encoding="utf-8"))
            if existing.get("fingerprint") == fingerprint:
                print(f"[SKIP] {book_slug}: already processed and up-to-date.", flush=True)
                return existing
        except (OSError, json.JSONDecodeError):
            pass

    raw_records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total_pages = len(raw_records)
    if total_pages == 0:
        raise RuntimeError(f"Empty OCR JSONL: {jsonl_path}")

    first_rec = raw_records[0]
    meta = {
        "textbook": str(first_rec["textbook"]),
        "class": str(first_rec["class"]),
        "part": str(first_rec.get("part") or ""),
    }

    toc_page = find_toc_page(raw_records)
    chapters_catalog = BOOK_CHAPTERS.get(book_slug, [])

    kept_pages: list[dict] = []
    skipped_pages: list[dict] = []
    manual_review_pages: list[dict] = []
    uncertain_chapter_pages: list[dict] = []
    warnings: list[str] = []

    current_ch_idx: int | None = None

    for rec in raw_records:
        page_num = int(rec["page"])
        classification = classify_page(rec, toc_page=toc_page, total_pages=total_pages)

        if classification["action"] == "skip":
            skipped_pages.append(
                {
                    "page": page_num,
                    "category": classification["category"],
                    "reason": classification["reason"],
                    "kan_ratio": classification["kan_ratio"],
                    "word_count": classification["word_count"],
                }
            )
            continue

        clean_text, removed_notes = clean_page_text(rec.get("text", ""), class_label=meta["class"])
        clean_metrics = compute_text_metrics(clean_text)

        if int(clean_metrics["non_ws_chars"]) == 0:
            skipped_pages.append(
                {
                    "page": page_num,
                    "category": "empty_after_cleaning",
                    "reason": "Page had no remaining content after noise removal",
                    "kan_ratio": classification["kan_ratio"],
                    "word_count": 0,
                }
            )
            continue

        ch_idx, confidence, ch_warning = detect_page_chapter(
            raw_text=rec.get("text", ""),
            book_slug=book_slug,
            current_idx=current_ch_idx,
            is_first_content_page=(toc_page is not None and page_num == toc_page + 1),
        )
        if ch_idx is not None:
            current_ch_idx = ch_idx
            ch_info = chapters_catalog[ch_idx]
            chapter_label = f"ಅಧ್ಯಾಯ {ch_info['num']}: {ch_info['title']}"
            chapter_slug = f"ch{int(ch_info['num']):02d}"
        else:
            chapter_label = "Uncertain Chapter"
            chapter_slug = "ch00_uncertain"

        if confidence == "uncertain" and ch_warning:
            uncertain_chapter_pages.append(
                {
                    "page": page_num,
                    "assigned_chapter": chapter_label,
                    "warning": ch_warning,
                }
            )
            warnings.append(f"{book_slug} page {page_num}: {ch_warning}")

        if classification["manual_review"]:
            manual_review_pages.append(
                {
                    "page": page_num,
                    "category": classification["category"],
                    "reason": classification["reason"],
                    "kan_ratio": classification["kan_ratio"],
                    "word_count": clean_metrics["word_count"],
                    "chapter": chapter_label,
                }
            )

        kept_pages.append(
            {
                "page": page_num,
                "category": classification["category"],
                "chapter": chapter_label,
                "chapter_slug": chapter_slug,
                "chapter_confidence": confidence,
                "clean_text": clean_text,
                "word_count": clean_metrics["word_count"],
                "char_count": len(clean_text),
                "kan_ratio": clean_metrics["kan_ratio"],
                "removed_lines_count": len(removed_notes),
            }
        )

    # Group consecutive kept pages by chapter (never mixing different chapters)
    all_chunks: list[dict] = []
    chapter_groups: list[tuple[str, str, list[dict]]] = []
    for page_obj in kept_pages:
        ch_label = str(page_obj["chapter"])
        ch_slug = str(page_obj["chapter_slug"])
        if chapter_groups and chapter_groups[-1][0] == ch_label:
            chapter_groups[-1][2].append(page_obj)
        else:
            chapter_groups.append((ch_label, ch_slug, [page_obj]))

    for ch_label, ch_slug, group_pages in chapter_groups:
        ch_chunks = chunk_chapter_pages(
            chapter_pages=group_pages,
            meta=meta,
            chapter_label=ch_label,
            chapter_slug=ch_slug,
        )
        all_chunks.extend(ch_chunks)

    # Save per-book chunk JSONL and readable TXT
    jsonl_content = "\n".join(json.dumps(c, ensure_ascii=False) for c in all_chunks)
    if jsonl_content:
        jsonl_content += "\n"
    save_text_atomic(book_chunks_jsonl, jsonl_content)
    save_text_atomic(book_clean_txt, format_readable_chunks(all_chunks, meta["textbook"]))

    word_counts = [int(c["word_count"]) for c in all_chunks]
    summary = {
        "book_slug": book_slug,
        "textbook": meta["textbook"],
        "class": meta["class"],
        "part": meta["part"],
        "source_jsonl": str(jsonl_path),
        "fingerprint": fingerprint,
        "toc_page": toc_page,
        "input_pages": total_pages,
        "processed_pages": len(kept_pages),
        "skipped_pages_count": len(skipped_pages),
        "chunks_count": len(all_chunks),
        "min_chunk_words": min(word_counts) if word_counts else 0,
        "avg_chunk_words": round(sum(word_counts) / len(word_counts), 1) if word_counts else 0.0,
        "max_chunk_words": max(word_counts) if word_counts else 0,
        "skipped_pages": skipped_pages,
        "manual_review_pages": manual_review_pages,
        "uncertain_chapter_pages": uncertain_chapter_pages,
        "warnings": warnings,
        "output_files": {
            "chunks_jsonl": str(book_chunks_jsonl),
            "clean_txt": str(book_clean_txt),
        },
    }
    save_json_atomic(book_summary_json, summary)

    print(
        f"[DONE] {book_slug}: {total_pages} input -> {len(kept_pages)} kept, "
        f"{len(skipped_pages)} skipped, {len(all_chunks)} chunks "
        f"(words min/avg/max: {summary['min_chunk_words']}/"
        f"{summary['avg_chunk_words']}/{summary['max_chunk_words']})",
        flush=True,
    )
    return summary


def combine_all_outputs(summaries: list[dict], processed_dir: Path) -> dict:
    """Combine per-book chunk files cleanly (no duplication) and build cleaning_report.json."""
    combined_chunks: list[dict] = []
    combined_txt_parts: list[str] = []

    for summary in summaries:
        chunks_path = Path(summary["output_files"]["chunks_jsonl"])
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                combined_chunks.append(json.loads(line))
        clean_txt_path = Path(summary["output_files"]["clean_txt"])
        combined_txt_parts.append(clean_txt_path.read_text(encoding="utf-8").strip())

    all_jsonl_path = processed_dir / "all_textbooks_chunks.jsonl"
    all_txt_path = processed_dir / "all_textbooks_clean.txt"
    report_path = processed_dir / "cleaning_report.json"

    all_jsonl_text = "\n".join(json.dumps(c, ensure_ascii=False) for c in combined_chunks)
    if all_jsonl_text:
        all_jsonl_text += "\n"
    save_text_atomic(all_jsonl_path, all_jsonl_text)
    save_text_atomic(all_txt_path, "\n\n".join(combined_txt_parts) + "\n")

    word_counts = [int(c["word_count"]) for c in combined_chunks]
    total_input = sum(int(s["input_pages"]) for s in summaries)
    total_processed = sum(int(s["processed_pages"]) for s in summaries)
    total_skipped = sum(int(s["skipped_pages_count"]) for s in summaries)

    all_manual_review = [
        {"book_slug": s["book_slug"], **item}
        for s in summaries
        for item in s["manual_review_pages"]
    ]
    all_uncertain = [
        {"book_slug": s["book_slug"], **item}
        for s in summaries
        for item in s["uncertain_chapter_pages"]
    ]
    all_warnings = [w for s in summaries for w in s["warnings"]]

    report = {
        "generated_at": utc_now_iso(),
        "pipeline_version": PIPELINE_VERSION,
        "books_count": len(summaries),
        "total_input_pages": total_input,
        "total_processed_pages": total_processed,
        "total_skipped_pages": total_skipped,
        "total_chunks": len(combined_chunks),
        "chunk_word_stats": {
            "min": min(word_counts) if word_counts else 0,
            "avg": round(sum(word_counts) / len(word_counts), 1) if word_counts else 0.0,
            "max": max(word_counts) if word_counts else 0,
        },
        "manual_review_count": len(all_manual_review),
        "uncertain_chapter_count": len(all_uncertain),
        "warnings_count": len(all_warnings),
        "output_files": {
            "all_chunks_jsonl": str(all_jsonl_path),
            "all_clean_txt": str(all_txt_path),
            "cleaning_report_json": str(report_path),
        },
        "books": [
            {
                "book_slug": s["book_slug"],
                "textbook": s["textbook"],
                "class": s["class"],
                "part": s["part"],
                "toc_page": s["toc_page"],
                "input_pages": s["input_pages"],
                "processed_pages": s["processed_pages"],
                "skipped_pages_count": s["skipped_pages_count"],
                "chunks_count": s["chunks_count"],
                "min_chunk_words": s["min_chunk_words"],
                "avg_chunk_words": s["avg_chunk_words"],
                "max_chunk_words": s["max_chunk_words"],
                "skipped_pages": s["skipped_pages"],
                "manual_review_pages": s["manual_review_pages"],
                "uncertain_chapter_pages": s["uncertain_chapter_pages"],
                "output_files": s["output_files"],
            }
            for s in summaries
        ],
        "manual_review_pages": all_manual_review,
        "uncertain_chapter_pages": all_uncertain,
        "warnings": all_warnings,
    }
    save_json_atomic(report_path, report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for clean_and_chunk.py."""
    parser = argparse.ArgumentParser(
        description="Clean and chunk Kannada OCR JSONL textbooks into data/processed/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess all books even if cached summaries match current OCR inputs.",
    )
    return parser


def main() -> int:
    """Run cleaning and chunking across all textbooks in data/ocr/."""
    args = build_arg_parser().parse_args()
    jsonl_files = find_ocr_jsonl_files(DEFAULT_OCR_DIR)
    if not jsonl_files:
        print(f"Error: No OCR JSONL files found in {DEFAULT_OCR_DIR}", file=sys.stderr)
        return 1

    DEFAULT_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    for jsonl_path in jsonl_files:
        summary = process_single_book(
            jsonl_path=jsonl_path,
            processed_dir=DEFAULT_PROCESSED_DIR,
            force=args.force,
        )
        summaries.append(summary)

    report = combine_all_outputs(summaries, DEFAULT_PROCESSED_DIR)
    print("\n=== Cleaning & Chunking Summary ===", flush=True)
    print(f"Total input pages     : {report['total_input_pages']}", flush=True)
    print(f"Processed pages       : {report['total_processed_pages']}", flush=True)
    print(f"Skipped pages         : {report['total_skipped_pages']}", flush=True)
    print(f"Total chunks          : {report['total_chunks']}", flush=True)
    stats = report["chunk_word_stats"]
    print(f"Chunk words min/avg/max: {stats['min']} / {stats['avg']} / {stats['max']}", flush=True)
    print(f"Manual review pages   : {report['manual_review_count']}", flush=True)
    print(f"Uncertain chapters    : {report['uncertain_chapter_count']}", flush=True)
    print(f"Report JSON           : {report['output_files']['cleaning_report_json']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
