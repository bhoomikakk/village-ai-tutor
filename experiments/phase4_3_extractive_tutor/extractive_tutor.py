#!/usr/bin/env python3
"""Phase 4.3: Offline Extractive Kannada Textbook Tutor.

Reuses the existing Stage 3 SQLite FTS5 retriever (scripts/retrieve_textbook.py)
and 316 processed textbook chunks to answer Kannada, English, and mixed-language
Class 6-8 Science questions using verbatim textbook sentences and verified
SQLite citations—with strict abstention and zero LLM hallucination.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from retrieve_textbook import (  # noqa: E402
    DEFAULT_DB_PATH,
    TextbookRetriever,
    build_query_concepts,
    is_kannada_word,
    normalize_kannada_for_search,
)


ABSTENTION_MESSAGE_KN = (
    "ಈ ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಮಾಹಿತಿ 6, 7 ಮತ್ತು 8ನೇ ತರಗತಿಯ "
    "ವಿಜ್ಞಾನ ಪಠ್ಯಪುಸ್ತಕಗಳಲ್ಲಿ ಕಂಡುಬಂದಿಲ್ಲ."
)
ABSTENTION_MESSAGE_EN = (
    "No matching textbook passage was found in the Class 6-8 Science textbooks."
)

# Explanatory cues commonly found in Karnataka State Board Kannada Science definitions/explanations.
EXPLANATORY_CUES = (
    "ಎನ್ನುತ್ತಾರೆ",
    "ಎನ್ನುವರು",
    "ಕರೆಯುತ್ತಾರೆ",
    "ಕರೆಯುವರು",
    "ಕರೆಯಲಾಗುತ್ತದೆ",
    "ವ್ಯಾಖ್ಯಾನ",
    "ಏಕಮಾನ",
    "ಉಂಟಾಗುತ್ತದೆ",
    "ಉಂಟುಮಾಡುತ್ತದೆ",
    "ಹೊಂದಿರುತ್ತದೆ",
    "ಹೊಂದಿವೆ",
    "ಹೊಂದಿರುತ್ತವೆ",
    "ಸಹಾಯ ಮಾಡುತ್ತ",
    "ಅತ್ಯಗತ್ಯ",
    "ಹೀರಿಕೊಳ್ಳುತ್ತದೆ",
    "ಪರಿವರ್ತಿಸುವ ಪ್ರಕ್ರಿಯೆ",
    "ಬದಲಾಗುವ",
    "ತಯಾರಿಸುತ್ತವೆ",
    "ಬಳಸುತ್ತವೆ",
    "ವಿಭಿನ್ನ",
    "ವ್ಯತ್ಯಾಸ",
    "ಮುಖ್ಯ ಬೇರ",
    "ಗೊಂಚಲಾಗಿ",
    "ಕವಲೊಡೆದು",
    "ರೂಪದಲ್ಲಿ",
    "ಮೋಡಗಳ",
    "ಸಾಂದ್ರೀಕರಣ",
    "ಉದಾಹರಣೆ",
    "ಎಂದೂ ಕರೆಯಲಾಗುತ್ತದೆ",
    "ಎಂದೂ ಕರೆಯುವರು",
    "ಬಳಸಲಾಗುತ್ತದೆ",
    "ಮೇಲ್ಮೈಯನ್ನು ಹೊಂದಿರುವ",
    "ಅಳೆಯಲು",
    "ಉಬ್ಬಿರುವ",
    "ಉಬ್ಬರುವ",
    "ಒಳಮುಖವಾಗಿ",
    "ಹೊರಮುಖವಾಗಿ",
    "ಲಕ್ಷಣ",
    "ಪ್ರಕಾರ",
    "ಘಟಕಗಳು",
    "ಪರಮಾಣುಗಳು",
    "ವಿಭಜಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ",
    "ಸಂಯೋಜಿಸಿ ಉಂಟಾದ",
    "ಸಂಯೋಗಗೊಂಡು",
    "ವಕ್ರವಾಗಿರುವ",
    "ಕರೆಯಲ್ಪಡುವ",
    "ಪ್ರತಿವರ್ತಿಸುವುದಿಲ್ಲ",
    "ರಾಸಾಯನಿಕವಾಗಿ",
    "ಬೆರೆಯುವಿಕೆಯಿ",
)

# Generic relational/question concepts down-weighted for sentence diversity selection.
META_QUERY_CONCEPTS = {
    "ನಡುವಿನ",
    "ನಡುವೆ",
    "ವ್ಯತ್ಯಾಸ",
    "ತಿಳಿಸಿ",
    "ಹೇಳಿ",
    "ಕೊಡಿ",
    "ಉದಾಹರಣೆ",
    "ವಿಧಾನ",
    "ಬಗ್ಗೆ",
    "ಪ್ರಕ್ರಿಯೆ",
    "ಪಾತ್ರ",
    "ಕಾರಣ",
    "ಕೆಲಸ",
    "ಬಳಸಿ",
    "ಬಳಸುತ್ತಾರೆ",
    "ಕಾಣುತ್ತದೆ",
    "ಆಗುತ್ತದೆ",
    "ಉಂಟಾಗುತ್ತದೆ",
    "ಹೊಂದಿದೆ",
    "ರೂಪದಲ್ಲಿ",
    "ಗುಣ",
    "ಗುಣಗಳು",
    "ಮಾಡುತ್ತದೆ",
    "ಮಾಡುತ್ತವೆ",
    "ಅನ್ವೇಷಣೆ",
    "ಬದಲಾಗುತ್ತವೆ",
    "ಹೇಗಿರುತ್ತದೆ",
    "ಸೇರಿಸುತ್ತಾರೆ",
    "ಪರೀಕ್ಷೆ",
    "ಪರೀಕ್ಷೆಗೆ",
    "ಬರುವ",
    "ಬಳಕೆ",
    "ನಡೆಸುತ್ತದೆ",
    "ನಡೆಯುತ್ತದೆ",
}

# Imperative verbs / textbook exercise markers that indicate homework prompts or classroom
# instructions rather than explanatory science answers.
ACTIVITY_IMPERATIVE_MARKERS = (
    "ದಾಖಲಿಸಿ",
    "ಸಂಗ್ರಹಿಸಿ",
    "ಮಾಡೋಣ",
    "ವಿನ್ಯಾಸಗೊಳಿಸಿ",
    "ರಚಿಸಿ",
    "ಹುಡುಕಿ",
    "ಹುಡುಕೋಣ",
    "ವರ್ಗೀಕರಿಸಿ",
    "ವರ್ಗಿಕರಿಸಿ",
    "ಪಟ್ಟಿ ಮಾಡಿ",
    "ಪಟ್ಟಿ ಮಾಡ",
    "ಪ್ರಯತ್ನಿಸಿ",
    "ಪ್ರಯತ್ನಿಸೋಣ",
    "ಪರೀಕ್ಷಿಸಿ",
    "ಪರೀಕ್ಷಿಸೋಣ",
    "ಚರ್ಚಿಸಿ",
    "ಬರೆಯಿರಿ",
    "ತಿಳಿಸಿ",
    "ಗಮನಿಸಿ",
    "ವೀಕ್ಷಿಸಿ",
    "ನಿರೂಪಿಸಿ",
    "ಪುನರಾವರ್ತಿಸಿ",
    "ತೆಗೆದುಕೊಳ್ಳಿ",
    "ಅನ್ವೇಷಿಸೋಣ",
    "ತಿಳಿಯೋಣ",
    "ನಟಿಸಿ",
    "ನಟಸುತ್ತದೆ",
    "ನಟಿಸುತ್ತದೆ",
    "ಗುಂಪುಗಳಲ್ಲಿ ಕೆಲಸ ಮಾಡಿ",
    "ಕಾಮಿಕ್",
    "ಸಮರ್ಥನೀಯವಾಗಿ",
    "ಅಂತರಜಾಲ ಪರಿಕರಗಳು",
    "ಕಲಿಕೆಯ ಪ್ರಶ್ನೆ",
    "ಅಭ್ಯಾಸ",
    "ವಿವರಿಸಿ",
)

# Interrogative tokens missed by base stopwords that should not count as topic hits.
EXTRA_INTERROGATIVE_STOPWORDS = {
    "ಎಷ್ಟು",
    "ಯಾವಾಗ",
    "ಹೇಗಿದೆ",
}


def detect_query_language(query: str) -> str:
    """Classify query as 'kannada', 'english', or 'mixed'."""
    has_kan = is_kannada_word(query)
    has_en = bool(re.search(r"[A-Za-z]{2,}", query))
    if has_kan and has_en:
        return "mixed"
    if has_kan:
        return "kannada"
    return "english"


def is_readable_kannada_prose(line: str) -> bool:
    """Return True if a verbatim textbook line is readable Kannada prose (not OCR debris/labels)."""
    s = line.strip()
    words = s.split()
    if not s or len(words) < 4:
        return False
    # Reject short unpunctuated section/chapter titles (e.g. 'ಮಂಡಲಗಳು ಮತ್ತು ಅದರ ಘಟಕಗಳು')
    if len(words) <= 5 and not s.endswith((".", "।", "?", "!")):
        return False

    kan_chars = sum(1 for c in s if 0x0C80 <= ord(c) <= 0x0CFF)
    non_space = sum(1 for c in s if not c.isspace())
    if non_space == 0 or (kan_chars / non_space) < 0.58:
        return False

    # Filter figure/table captions and short numbered multiple-choice prompts
    if re.match(r"^(ಚಿತ್ರ|ಕೋಷ್ಟಕ|ಟೋ)\b", s):
        return False
    if re.match(r"^[\(\[]?[0-9a-zA-Z೦-೯]+[\)\].:]", s) and (
        len(s.split()) < 8 or s.count("(") >= 2
    ):
        return False
    if s.count("(") >= 2 and s.count("/") >= 1:
        return False
    return True


def split_verbatim_units(chunk_text: str) -> list[str]:
    """Extract verbatim sentence/line units from a chunk without altering wording."""
    units: list[str] = []
    for raw_line in chunk_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Keep exact line substrings when splitting multi-sentence lines
        parts = re.split(r"(?<=[?!।])\s+|(?<=[^\d\s]\.)\s+", line)
        for part in parts:
            s = part.strip()
            if s:
                units.append(s)
    return units


def is_activity_or_homework_sentence(sentence: str, norm: str | None = None) -> bool:
    """Return True if a verbatim textbook line is an exercise prompt, MCQ, or activity task."""
    s = sentence.strip()
    n = norm if norm is not None else normalize_kannada_for_search(s)

    # Direct student questions / textbook exercise questions (including minor OCR tail like '?$e.')
    if s.endswith(("?", "?)")) or re.search(r"\?[^\u0c80-\u0cff]{0,3}\.?$", s):
        return True

    # Multiple-choice option prefixes (including OCR empty '() ') or numbered homework prompts
    if re.match(r"^\s*\([^\)]{0,5}\)\s+", s) or re.match(r"^\s*[0-9೦-೯a-zA-Z]+[\.\)]\s+", s):
        return True
    if "ಪ್ರತಿಪಾದನೆ:" in s or "ಕಾರಣ:" in s:
        return True

    # Classroom activity instructions and homework imperatives
    if any(marker in s or marker in n for marker in ACTIVITY_IMPERATIVE_MARKERS):
        return True

    return False


def detect_ocr_flags(sentence: str) -> list[dict]:
    """Detect questionable OCR artifacts in a verbatim sentence without altering it."""
    flags: list[dict] = []
    s = sentence.strip()
    if not s:
        return flags

    # 1. Kannada digit '೦' (U+0CE6) inside/adjacent to Kannada letters (anusvara confusion)
    zero_hits = re.findall(
        r"[\u0c80-\u0ce5\u0ce7-\u0cff]+\u0ce6[\u0c80-\u0cff]*|\u0ce6[\u0c85-\u0cb9\u0cde][\u0c80-\u0cff]*",
        s,
    )
    if zero_hits:
        flags.append(
            {
                "code": "zero_as_anusvara",
                "detail": "Kannada digit '೦' appears inside Kannada word (likely OCR anusvara 'ಂ').",
                "examples": zero_hits[:3],
            }
        )

    # 2. Leading isolated numeral before Kannada text (likely bullet glyph misread as digit)
    if re.match(r"^\s*\d+\s+[\u0c80-\u0cff]", s):
        flags.append(
            {
                "code": "leading_bullet_digit",
                "detail": "Leading isolated numeral before Kannada prose (likely OCR bullet character).",
                "examples": [s.split()[0]],
            }
        )

    # 3. Stray OCR punctuation/symbols or mixed ASCII-Kannada tokens inside Kannada prose
    stray_syms = re.findall(r"[|$«»~]", s)
    mixed_tokens = re.findall(
        r"(?:\d+\.[0-9]+[A-Za-z\u0c80-\u0cff]{1,2}|[A-Za-z]+[\u0c80-\u0cff]+)",
        s,
    )
    if stray_syms or mixed_tokens:
        flags.append(
            {
                "code": "stray_ocr_symbol_or_mixed_token",
                "detail": "Stray symbol or mixed script/figure token detected inside OCR prose.",
                "examples": (stray_syms + mixed_tokens)[:4],
            }
        )

    # 4. Unbalanced parentheses or dangling quotes
    if s.count("(") != s.count(")") or (s.count('"') % 2 == 1):
        flags.append(
            {
                "code": "unbalanced_punctuation",
                "detail": "Unmatched parenthesis or quotation mark in extracted line.",
                "examples": [s[-24:] if len(s) > 24 else s],
            }
        )

    # 5. Incomplete sentence boundary (ellipsis, missing terminal punctuation, leading bullet mark)
    if s.endswith("...") or s.startswith("* ") or not s.endswith((".", "।", "?", "!", ".'", '."', ".”")):
        flags.append(
            {
                "code": "incomplete_sentence_boundary",
                "detail": "Extracted unit lacks clean sentence-ending punctuation or starts with bullet mark.",
                "examples": [s[-24:] if len(s) > 24 else s],
            }
        )

    return flags


def classify_domain_concepts(concepts: list[list[str]]) -> list[bool]:
    """Identify which query concept groups are domain entities vs generic relational words."""
    flags: list[bool] = []
    for variants in concepts:
        is_meta = any(v in META_QUERY_CONCEPTS for v in variants)
        flags.append(not is_meta)
    if not any(flags):
        return [True] * len(concepts)
    return flags


def score_sentence_candidate(
    sentence: str,
    concepts: list[list[str]],
    is_domain_concept: list[bool],
    chunk_rank: int,
    chunk_score: float,
) -> tuple[float, int, list[int], list[int]]:
    """Score a verbatim textbook sentence and return (score, domain_hits, all_hit_ids, domain_hit_ids)."""
    if not is_readable_kannada_prose(sentence):
        return -10.0, 0, [], []

    norm = normalize_kannada_for_search(sentence)
    if is_activity_or_homework_sentence(sentence, norm):
        return -12.0, 0, [], []

    matched_domain = 0
    matched_meta = 0
    partial_hits = 0.0
    all_hit_ids: list[int] = []
    domain_hit_ids: list[int] = []

    for idx, variants in enumerate(concepts):
        if any(v and v in norm for v in variants):
            all_hit_ids.append(idx)
            if is_domain_concept[idx]:
                matched_domain += 1
                domain_hit_ids.append(idx)
            else:
                matched_meta += 1
        elif is_domain_concept[idx]:
            for v in variants:
                if len(v) >= 5 and is_kannada_word(v):
                    if v[:4] in norm or v[-4:] in norm:
                        partial_hits += 0.5
                        break

    if matched_domain == 0 and matched_meta == 0 and partial_hits == 0.0:
        return 0.0, 0, [], []

    cue_hits = sum(1 for cue in EXPLANATORY_CUES if cue in norm)
    score = (matched_domain * 3.5) + (matched_meta * 0.8) + (partial_hits * 1.0)
    score += cue_hits * 2.0
    if cue_hits == 0:
        score -= 2.5

    # Mild chunk ranking preference without starving earlier definition chunks at ranks 6-10
    score += max(0.0, 0.5 - 0.05 * chunk_rank) + min(chunk_score, 12.0) * 0.03

    # Prefer syntactically complete declarative textbook sentences over OCR wrap fragments
    if sentence.endswith((".", "।", ".'", '."', ".”")):
        score += 1.2
    elif not sentence.endswith(("?", "!")):
        score -= 1.8

    # Penalize multi-column OCR merges ('|'), bullet digits, and passive activity mentions
    if "|" in sentence or "$" in sentence:
        score -= 5.0
    if re.match(r"^\s*\d+\s+[\u0c80-\u0cff]", sentence):
        score -= 1.0
    if sentence.endswith((")", "-")):
        score -= 2.5
    if re.match(r"^\*\s+", sentence):
        score -= 1.8
    if any(w in sentence for w in ("ಚಟುವಟಿಕೆ", "ಕೋಷ್ಟಕ", "ಚಿತ್ರ", "ತೋರಿಸಿರುವಂತೆ", "ನೋಡಿರಬಹುದು")):
        score -= 1.2
    if re.search(r"\d+\.\d+\s*:", sentence):
        score -= 2.2
    last_word = sentence.split()[-1]
    if (
        not sentence.endswith((".", "।", "?", "!"))
        and (
            (len(last_word) <= 3 and last_word not in ("ಇದೆ", "ಹೌದು"))
            or last_word in ("ನಾವು", "ನೀವು", "ಮತ್ತು", "ಅಥವಾ", "ಆದರೆ", "ಒಂದು", "ಈ", "ಆ", "ಅವು", "ಇವು", "ಅದರ", "ಅದನ್ನು")
        )
    ):
        score -= 3.0

    # Slight preference for complete explanatory sentences over fragments
    word_count = len(sentence.split())
    if 7 <= word_count <= 34:
        score += 0.5

    total_matched = matched_domain + matched_meta
    return round(score, 4), total_matched, all_hit_ids, (domain_hit_ids if cue_hits >= 1 else [])


def format_class_label_kn(class_code: str) -> str:
    """Format 'class6' -> '6ನೇ ತರಗತಿ'."""
    m = re.search(r"\d+", class_code or "")
    return f"{m.group(0)}ನೇ ತರಗತಿ" if m else class_code


def format_citation_line(cite: dict) -> str:
    """Format a verified SQLite citation record into readable Kannada."""
    pages = cite.get("page_numbers") or []
    if len(pages) == 1:
        pages_str = f"ಪುಟ {pages[0]}"
    elif pages:
        pages_str = f"ಪುಟಗಳು {pages[0]}–{pages[-1]}"
    else:
        pages_str = "ಪುಟ ಲಭ್ಯವಿಲ್ಲ"
    cls_kn = format_class_label_kn(str(cite["class"]))
    return f"{cls_kn} | {cite['textbook']} | {cite['chapter']} | {pages_str}"


def build_citations_for_sentences(
    selected: list[dict],
    retrieved_by_id: dict[str, dict],
) -> list[dict]:
    """Attach deduplicated verified SQLite metadata only for chunks that supplied sentences."""
    seen: set[str] = set()
    citations: list[dict] = []
    for item in selected:
        cid = item["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)
        chunk = retrieved_by_id[cid]
        citations.append(
            {
                "chunk_id": chunk["chunk_id"],
                "class": chunk["class"],
                "subject": chunk["subject"],
                "textbook": chunk["textbook"],
                "part": chunk["part"],
                "chapter": chunk["chapter"],
                "page_numbers": chunk["page_numbers"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
            }
        )
    return citations


class ExtractiveTextbookTutor:
    """Offline extractive QA tutor grounded strictly in Class 6-8 Kannada textbooks."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.retriever = TextbookRetriever(db_path=db_path)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.retriever.close()

    def __enter__(self) -> "ExtractiveTextbookTutor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def answer_question(
        self,
        query: str,
        class_filter: str | None = None,
        top_k_chunks: int = 3,
        min_sentences: int = 2,
        max_sentences: int = 5,
    ) -> dict:
        """Retrieve relevant chunks and extract 2-5 verbatim explanatory Kannada sentences."""
        t0 = time.monotonic()
        query_lang = detect_query_language(query)

        # Fetch a wider chunk pool (up to 10) so earlier definition sections compete
        # alongside summary and later chapter sections before sentence selection.
        fetch_k = min(10, max(int(top_k_chunks) * 3, 10))
        ret = self.retriever.search(
            query=query,
            top_k=fetch_k,
            class_filter=class_filter,
        )
        retrieval_ms = float(ret["latency_ms"])

        if not ret["found"] or not ret["results"]:
            return {
                "query": query,
                "query_language": query_lang,
                "class_filter": class_filter,
                "found": False,
                "abstention_reason": ret.get("abstention_reason"),
                "message_kn": ABSTENTION_MESSAGE_KN,
                "message_en": ABSTENTION_MESSAGE_EN,
                "answer_text": ABSTENTION_MESSAGE_KN,
                "extracted_sentences": [],
                "ocr_review_needed": False,
                "ocr_review_count": 0,
                "citations": [],
                "formatted_citations": [],
                "retrieval_top_score": ret.get("top_score", 0.0),
                "latency_ms": {
                    "retrieval": retrieval_ms,
                    "extraction": 0.0,
                    "total": round((time.monotonic() - t0) * 1000, 2),
                },
            }

        t_ext = time.monotonic()
        concepts = [
            c
            for c in build_query_concepts(query)
            if not any(v in EXTRA_INTERROGATIVE_STOPWORDS for v in c)
        ]
        is_domain_concept = classify_domain_concepts(concepts)
        retrieved_results = ret["results"]
        retrieved_by_id = {r["chunk_id"]: r for r in retrieved_results}

        candidates: list[dict] = []
        seen_norm_sentences: set[str] = set()

        for c_rank, chunk in enumerate(retrieved_results):
            units = split_verbatim_units(chunk["text"])
            for u_idx, sent in enumerate(units):
                norm_s = normalize_kannada_for_search(sent)
                if norm_s in seen_norm_sentences:
                    continue
                sc, matched_cnt, all_hits, dom_hits = score_sentence_candidate(
                    sentence=sent,
                    concepts=concepts,
                    is_domain_concept=is_domain_concept,
                    chunk_rank=c_rank,
                    chunk_score=float(chunk["score"]),
                )
                if sc <= 0.5:
                    continue
                seen_norm_sentences.add(norm_s)
                candidates.append(
                    {
                        "sentence": sent,
                        "score": sc,
                        "matched_concepts": matched_cnt,
                        "all_hit_ids": set(all_hits),
                        "domain_hit_ids": set(dom_hits),
                        "chunk_rank": c_rank,
                        "unit_index": u_idx,
                        "chunk_id": chunk["chunk_id"],
                        "class": chunk["class"],
                        "textbook": chunk["textbook"],
                        "part": chunk["part"],
                        "chapter": chunk["chapter"],
                        "page_numbers": chunk["page_numbers"],
                    }
                )

        # Level-2 abstention: reject when no prose sentence matches concepts, or when
        # a multi-concept query only achieves weak single-concept accidental overlap.
        has_positive_concept_match = any(c["matched_concepts"] > 0 for c in candidates)
        best_matched = max((c["matched_concepts"] for c in candidates), default=0)
        weak_overlap = (
            len(concepts) >= 3
            and best_matched < 2
            and float(ret.get("top_score", 0.0)) < 9.0
        )
        if not candidates or not has_positive_concept_match or weak_overlap:
            ext_ms = round((time.monotonic() - t_ext) * 1000, 2)
            reason = (
                "Only weak single-concept overlap found for multi-concept query."
                if weak_overlap and candidates and has_positive_concept_match
                else "Retrieved chunks had no readable Kannada prose sentence matching query concepts."
            )
            return {
                "query": query,
                "query_language": query_lang,
                "class_filter": class_filter,
                "found": False,
                "abstention_reason": reason,
                "message_kn": ABSTENTION_MESSAGE_KN,
                "message_en": ABSTENTION_MESSAGE_EN,
                "answer_text": ABSTENTION_MESSAGE_KN,
                "extracted_sentences": [],
                "ocr_review_needed": False,
                "ocr_review_count": 0,
                "citations": [],
                "formatted_citations": [],
                "retrieval_top_score": ret.get("top_score", 0.0),
                "latency_ms": {
                    "retrieval": retrieval_ms,
                    "extraction": ext_ms,
                    "total": round((time.monotonic() - t0) * 1000, 2),
                },
            }

        # Greedy concept-balanced selection: ensure comparison / multi-entity questions
        # (e.g. convex + concave mirror; element + compound + mixture) cover all requested entities.
        remaining = list(candidates)
        remaining.sort(key=lambda x: (-x["score"], x["chunk_rank"], x["unit_index"]))
        top_score = remaining[0]["score"]

        covered_domain_ids: set[int] = set()
        selected: list[dict] = []

        while remaining and len(selected) < max_sentences:
            best_idx = 0
            best_effective = -1e9
            for idx, cand in enumerate(remaining):
                uncovered_new = len(cand["domain_hit_ids"] - covered_domain_ids)
                effective = cand["score"] + (uncovered_new * 5.0)
                # Once min_sentences are picked, require either new entity coverage or high score
                if len(selected) >= min_sentences and uncovered_new == 0 and cand["score"] < top_score * 0.45:
                    continue
                if effective > best_effective:
                    best_effective = effective
                    best_idx = idx
            if best_effective <= -1e8:
                break
            chosen = remaining.pop(best_idx)
            selected.append(chosen)
            covered_domain_ids.update(chosen["domain_hit_ids"])

        # Preserve natural textbook reading order (primary chunk order, then unit order)
        selected.sort(key=lambda x: (x["chunk_rank"], x["unit_index"]))

        extracted_payload: list[dict] = []
        ocr_review_count = 0
        for item in selected:
            ocr_flags = detect_ocr_flags(item["sentence"])
            if ocr_flags:
                ocr_review_count += 1
            extracted_payload.append(
                {
                    "sentence": item["sentence"],
                    "score": item["score"],
                    "matched_concepts": item["matched_concepts"],
                    "chunk_id": item["chunk_id"],
                    "chapter": item["chapter"],
                    "page_numbers": item["page_numbers"],
                    "ocr_flags": ocr_flags,
                }
            )

        answer_text = "\n".join(item["sentence"] for item in selected)
        citations = build_citations_for_sentences(selected, retrieved_by_id)
        formatted_citations = [format_citation_line(c) for c in citations]

        ext_ms = round((time.monotonic() - t_ext) * 1000, 2)
        total_ms = round((time.monotonic() - t0) * 1000, 2)

        return {
            "query": query,
            "query_language": query_lang,
            "class_filter": class_filter,
            "found": True,
            "abstention_reason": None,
            "answer_text": answer_text,
            "extracted_sentences": extracted_payload,
            "ocr_review_needed": ocr_review_count > 0,
            "ocr_review_count": ocr_review_count,
            "citations": citations,
            "formatted_citations": formatted_citations,
            "retrieval_top_score": ret.get("top_score", 0.0),
            "latency_ms": {
                "retrieval": retrieval_ms,
                "extraction": ext_ms,
                "total": total_ms,
            },
        }


def main() -> int:
    """CLI entry point for querying the extractive Kannada textbook tutor."""
    parser = argparse.ArgumentParser(description="Offline Extractive Kannada Science Tutor.")
    parser.add_argument("query", help="Question in Kannada, English, or mixed language.")
    parser.add_argument("--class", dest="class_filter", help="Optional class filter (6, 7, or 8).")
    parser.add_argument("--max-sentences", type=int, default=5, help="Maximum sentences to extract.")
    parser.add_argument("--json", action="store_true", help="Print full JSON response.")
    args = parser.parse_args()

    with ExtractiveTextbookTutor() as tutor:
        res = tutor.answer_question(
            query=args.query,
            class_filter=args.class_filter,
            max_sentences=args.max_sentences,
        )

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    print(f"Query ({res['query_language']}): {res['query']}")
    if not res["found"]:
        print(f"Found: False | Reason: {res['abstention_reason']}")
        print(res["answer_text"])
        return 0

    print("\n--- Verbatim Textbook Answer ---")
    print(res["answer_text"])
    print("\n--- Verified Citations ---")
    for line in res["formatted_citations"]:
        print(f"  * {line}")
    print(f"\nLatency: {res['latency_ms']['total']} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
