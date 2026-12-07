#!/usr/bin/env python3
"""Offline Kannada textbook retrieval engine backed by SQLite FTS5 + BM25.

Supports Kannada, English, and mixed Kannada-English Class 6-8 Science queries
using:
- Careful Kannada OCR normalization (internal anusvara ೦->ಂ, ZWNJ removal, NFC)
- SQLite FTS5 unicode61 configured with Kannada Unicode tokenchars so Kannada
  words are never split at dependent vowel signs or halants
- Conservative Kannada suffix handling without mangling scientific roots
- Verified offline English-Kannada Class 6-8 Science glossary expansion
- FTS5 trigram fallback for minor OCR character variations
- Calibrated abstention (found=False) when no meaningful textbook match exists
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "retrieval" / "textbook_index.db"

# All codepoints in the Kannada Unicode block plus ZWNJ/ZWJ for FTS5 tokenchars.
KANNADA_TOKENCHARS = "".join(chr(c) for c in range(0x0C80, 0x0D00)) + "\u200c\u200d"

KANNADA_STOPWORDS = {
    "ಏನು",
    "ಏಕೆ",
    "ಹೇಗೆ",
    "ಯಾವುದು",
    "ಯಾವುವು",
    "ಯಾವ",
    "ಯಾರು",
    "ಎಲ್ಲಿ",
    "ಯಾವಾಗ",
    "ಎಂದರೆ",
    "ಎಂದರೇನು",
    "ಅಂದರೆ",
    "ಯಾವುವೆಂದರೆ",
    "ಹೇಗಾಗುತ್ತದೆ",
    "ಬಗ್ಗೆ",
    "ತಿಳಿಸಿ",
    "ವಿವರಿಸಿ",
    "ಹೇಳಿ",
    "ಬರೆಯಿರಿ",
    "ಮತ್ತು",
    "ಅಥವಾ",
    "ಇದು",
    "ಅದು",
    "ಇವು",
    "ಅವು",
    "ಆಗಿದೆ",
    "ಆಗುತ್ತದೆ",
    "ಎಂದು",
    "ಎಂಬ",
    "ಒಂದು",
    "ಹಾಗೂ",
    "ಸಹ",
    "ಕೂಡ",
    "ಇದೆ",
    "ಇವೆ",
    "ಇಲ್ಲ",
    "ನಮ್ಮ",
    "ನಿಮ್ಮ",
    "ರೀತಿ",
    "ಪ್ರಕಾರ",
    "ವ್ಯತ್ಯಾಸ",
    "ಉದಾಹರಣೆ",
    "ಉದಾಹರಣೆಗಳು",
    "ಮಾಡುವ",
    "ಮಾಡುವುದು",
    "ಮಾಡುತ್ತಾರೆ",
    "ಮಾಡಬಹುದು",
    "ಎಲ್ಲಿದೆ",
    "ಕೊಡಿ",
    "ವಿಧಾನ",
    "ವಿಧಾನವನ್ನು",
}

ENGLISH_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "about",
    "between",
    "can",
    "define",
    "describe",
    "did",
    "difference",
    "do",
    "does",
    "explain",
    "for",
    "from",
    "give",
    "how",
    "in",
    "is",
    "it",
    "me",
    "name",
    "of",
    "on",
    "or",
    "tell",
    "the",
    "to",
    "types",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "write",
}

# Unambiguous Kannada plural and case suffixes (longest first).
# Only stripped when the remaining stem has at least 3 Kannada codepoints.
KANNADA_LONG_SUFFIXES = (
    "ಗಳನ್ನು",
    "ಗಳಲ್ಲಿ",
    "ಗಳಿಂದ",
    "ಗಳಿಗೆ",
    "ಗಳೂ",
    "ಗಳು",
    "ಗಳ",
    "ಯನ್ನು",
    "ವನ್ನು",
    "ಅನ್ನು",
    "ಯಲ್ಲಿ",
    "ದಲ್ಲಿ",
    "ದಿಂದ",
    "ದಂತೆ",
    "ಯಾಗಿದೆ",
    "ವಾಗಿದೆ",
    "ಕ್ಕೆ",
    "ನ್ನು",
)

# Verified English -> Kannada Class 6-8 Science terminology glossary.
# Every Kannada term listed below was verified in data/processed/all_textbooks_chunks.jsonl.
ENGLISH_KANNADA_GLOSSARY: dict[str, list[str]] = {
    "acid": ["ಆಮ್ಲ", "ಆಮ್ಲೀಯ"],
    "acids": ["ಆಮ್ಲ"],
    "acidic": ["ಆಮ್ಲೀಯ"],
    "adolescence": ["ಹದಿಹರೆಯ"],
    "air": ["ಗಾಳಿ"],
    "animal": ["ಪ್ರಾಣಿ"],
    "animals": ["ಪ್ರಾಣಿಗಳು"],
    "atom": ["ಪರಮಾಣು"],
    "atoms": ["ಪರಮಾಣು"],
    "base": ["ಪ್ರತ್ಯಾಮ್ಲ", "ಪ್ರತ್ಯಾಮ್ಲೀಯ"],
    "bases": ["ಪ್ರತ್ಯಾಮ್ಲ"],
    "basic": ["ಪ್ರತ್ಯಾಮ್ಲೀಯ"],
    "bacteria": ["ಬ್ಯಾಕ್ಟೀರಿಯಾ"],
    "battery": ["ಬ್ಯಾಟರಿ"],
    "batteries": ["ಬ್ಯಾಟರಿ"],
    "boiling": ["ಕುದಿಯುವ"],
    "brittleness": ["ಬಿಧುರತೆ"],
    "carbohydrate": ["ಕಾರ್ಬೋಹೈಡ್ರೇಟ್"],
    "carbohydrates": ["ಕಾರ್ಬೋಹೈಡ್ರೇಟ್"],
    "cell": ["ಜೀವಕೋಶ"],
    "cells": ["ಜೀವಕೋಶ"],
    "chemical": ["ರಾಸಾಯನಿಕ"],
    "chlorophyll": ["ಕ್ಲೋರೋಫಿಲ್"],
    "circuit": ["ಮಂಡಲ"],
    "circuits": ["ಮಂಡಲಗಳು"],
    "compound": ["ಸಂಯುಕ್ತ"],
    "compounds": ["ಸಂಯುಕ್ತಗಳು"],
    "concave": ["ನಿಮ್ನ"],
    "condensation": ["ಸಾಂದ್ರೀಕರಣ"],
    "conduction": ["ವಹನ"],
    "constellation": ["ನಕ್ಷತ್ರಪುಂಜ"],
    "convection": ["ಸಂವಹನ"],
    "convex": ["ಪೀನ"],
    "cyclone": ["ಚಂಡಮಾರುತ"],
    "dicot": ["ದ್ವಿದಳ"],
    "digestion": ["ಜೀರ್ಣಕ್ರಿಯೆ"],
    "earth": ["ಭೂಮಿ"],
    "eclipse": ["ಗ್ರಹಣ"],
    "electric": ["ವಿದ್ಯುತ್"],
    "electricity": ["ವಿದ್ಯುಚ್ಛಕ್ತಿ", "ವಿದ್ಯುತ್"],
    "element": ["ಧಾತು"],
    "elements": ["ಧಾತುಗಳು"],
    "evaporation": ["ಆವಿಯಾಗುವಿಕೆ"],
    "fat": ["ಕೊಬ್ಬು"],
    "fats": ["ಕೊಬ್ಬು"],
    "fibre": ["ನಾರು"],
    "fibrous": ["ತಂತುಬೇರು"],
    "filtration": ["ಸೋಸುವಿಕೆ"],
    "force": ["ಬಲ"],
    "friction": ["ಘರ್ಷಣೆ"],
    "fungi": ["ಶಿಲೀಂಧ್ರ"],
    "fungus": ["ಶಿಲೀಂಧ್ರ"],
    "habitat": ["ಆವಾಸಸ್ಥಾನ"],
    "heat": ["ಉಷ್ಣ"],
    "iodine": ["ಅಯೋಡಿನ್"],
    "leaf": ["ಎಲೆ"],
    "leaves": ["ಎಲೆಗಳು"],
    "lens": ["ಮಸೂರ"],
    "lenses": ["ಮಸೂರಗಳು"],
    "light": ["ಬೆಳಕು"],
    "litmus": ["ಲಿಟ್ಮಸ್"],
    "magnet": ["ಕಾಂತ", "ಅಯಸ್ಕಾಂತ"],
    "magnets": ["ಕಾಂತಗಳು"],
    "magnetic": ["ಕಾಂತೀಯ"],
    "malleability": ["ಕುಟ್ಯತೆ"],
    "matter": ["ದ್ರವ್ಯ"],
    "measurement": ["ಅಳತೆ", "ಮಾಪನ"],
    "metal": ["ಲೋಹ"],
    "metals": ["ಲೋಹಗಳು"],
    "microbe": ["ಸೂಕ್ಷ್ಮಜೀವಿ"],
    "microorganism": ["ಸೂಕ್ಷ್ಮಜೀವಿ"],
    "microorganisms": ["ಸೂಕ್ಷ್ಮಜೀವಿಗಳು"],
    "mineral": ["ಖನಿಜ"],
    "minerals": ["ಖನಿಜ"],
    "mirror": ["ದರ್ಪಣ"],
    "mirrors": ["ದರ್ಪಣಗಳು"],
    "mixture": ["ಮಿಶ್ರಣ"],
    "mixtures": ["ಮಿಶ್ರಣಗಳು"],
    "molecule": ["ಅಣು"],
    "monocot": ["ಏಕದಳ"],
    "moon": ["ಚಂದ್ರ"],
    "motion": ["ಚಲನೆ"],
    "neutral": ["ತಟಸ್ಥ"],
    "nonmetal": ["ಅಲೋಹ"],
    "nonmetals": ["ಅಲೋಹಗಳು"],
    "photosynthesis": ["ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ"],
    "physical": ["ಭೌತ"],
    "plant": ["ಸಸ್ಯ"],
    "plants": ["ಸಸ್ಯಗಳು"],
    "pole": ["ಧ್ರುವ"],
    "poles": ["ಧ್ರುವಗಳು"],
    "pressure": ["ಒತ್ತಡ"],
    "protein": ["ಪ್ರೋಟೀನ್"],
    "proteins": ["ಪ್ರೋಟೀನ್"],
    "radiation": ["ವಿಕಿರಣ"],
    "reflection": ["ಪ್ರತಿಫಲನ"],
    "respiration": ["ಉಸಿರಾಟ"],
    "root": ["ಬೇರು"],
    "roots": ["ಬೇರುಗಳು"],
    "soil": ["ಮಣ್ಣು"],
    "solar": ["ಸೌರ", "ಸೌರವ್ಯೂಹ"],
    "solute": ["ದ್ರಾವ್ಯ"],
    "solution": ["ದ್ರಾವಣ"],
    "solvent": ["ದ್ರಾವಕ"],
    "star": ["ನಕ್ಷತ್ರ"],
    "stars": ["ನಕ್ಷತ್ರಗಳು"],
    "starch": ["ಪಿಷ್ಟ"],
    "stem": ["ಕಾಂಡ"],
    "stomach": ["ಜಠರ"],
    "stomata": ["ಪತ್ರರಂಧ್ರ"],
    "sun": ["ಸೂರ್ಯ"],
    "taproot": ["ತಾಯಿಬೇರು"],
    "temperature": ["ತಾಪ", "ತಾಪಮಾನ"],
    "thermometer": ["ತಾಪಮಾಪಕ"],
    "vaccine": ["ಲಸಿಕೆ"],
    "virus": ["ವೈರಸ್"],
    "vitamin": ["ಜೀವಸತ್ವ", "ವಿಟಮಿನ್"],
    "water": ["ನೀರು"],
}

# Calibrated from 42-question evaluation benchmark (see eval_retrieval.py):
# observed negative max = 4.9984, positive min = 8.5500 -> midpoint ~ 6.0-6.5.
DEFAULT_MIN_SCORE = 6.0


def normalize_kannada_for_search(text: str) -> str:
    """Normalize Kannada OCR text for search indexing and querying.

    - Preserves original display text separately in the DB.
    - Applies Unicode NFC normalization.
    - Converts OCR-confused internal Kannada zero '೦' (U+0CE6) to anusvara 'ಂ'
      (U+0C82) ONLY when immediately preceded by a non-digit Kannada character.
    - Removes ZWNJ/ZWJ so words like 'ಪ್ರೋಟೀನ್‌ಗಳು' and 'ಪ್ರೋಟೀನ್ಗಳು' match.
    """
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", text)
    norm = norm.replace("\u200c", "").replace("\u200d", "")
    # Replace Kannada digit 0 (U+0CE6) with anusvara (U+0C82) when inside Kannada words
    norm = re.sub(r"(?<=[\u0c80-\u0ce5\u0ce7-\u0cff])\u0ce6", "\u0c82", norm)
    # Also fix rare trailing ೦ immediately before Kannada consonant/vowel after space-less OCR
    norm = re.sub(r"\u0ce6(?=[\u0c85-\u0cb9\u0cde])", "\u0c82", norm)
    norm = norm.lower()
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def is_kannada_word(token: str) -> bool:
    """Return True if token contains at least one Kannada character."""
    return any(0x0C80 <= ord(ch) <= 0x0CFF for ch in token)


def extract_query_tokens(query: str) -> list[str]:
    """Extract normalized Kannada and English tokens from a user query."""
    norm = normalize_kannada_for_search(query)
    raw_tokens = re.findall(r"[\u0c80-\u0cff]+|[a-z0-9]+", norm)
    return [tok for tok in raw_tokens if len(tok) >= 2]


def strip_kannada_suffix_conservatively(token: str) -> str:
    """Strip unambiguous Kannada plural/case suffixes while protecting short roots."""
    if not is_kannada_word(token):
        return token
    for suffix in KANNADA_LONG_SUFFIXES:
        if token.endswith(suffix):
            stem = token[: -len(suffix)]
            if len(stem) >= 3:
                return stem
    return token


def build_query_concepts(query: str) -> list[list[str]]:
    """Build concept groups from a Kannada, English, or mixed query.

    Each concept is a list of search variants (exact token, conservative stem,
    and verified glossary translations for English science terms).
    """
    tokens = extract_query_tokens(query)
    concepts: list[list[str]] = []

    for tok in tokens:
        if is_kannada_word(tok):
            if tok in KANNADA_STOPWORDS:
                continue
            variants = [tok]
            stem = strip_kannada_suffix_conservatively(tok)
            if stem != tok:
                variants.append(stem)
            concepts.append(variants)
        else:
            if tok in ENGLISH_STOPWORDS:
                continue
            variants = [tok]
            if tok in ENGLISH_KANNADA_GLOSSARY:
                for kan_term in ENGLISH_KANNADA_GLOSSARY[tok]:
                    kan_norm = normalize_kannada_for_search(kan_term)
                    if kan_norm not in variants:
                        variants.append(kan_norm)
                    stem = strip_kannada_suffix_conservatively(kan_norm)
                    if stem not in variants:
                        variants.append(stem)
            concepts.append(variants)

    return concepts


def escape_fts_token(token: str) -> str:
    """Quote a token safely for SQLite FTS5 MATCH expressions."""
    safe = token.replace('"', "")
    return f'"{safe}"'


def build_fts_match_clause(concepts: list[list[str]]) -> str:
    """Construct an FTS5 MATCH string joining concept variants with OR."""
    parts: list[str] = []
    for variants in concepts:
        for var in variants:
            if not var:
                continue
            quoted = escape_fts_token(var)
            parts.append(quoted)
            if is_kannada_word(var) and len(var) >= 4:
                parts.append(f"{quoted}*")
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_parts: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            unique_parts.append(p)
    return " OR ".join(unique_parts)


def count_concept_hits(concepts: list[list[str]], norm_text: str, norm_chapter: str) -> tuple[int, int, list[str]]:
    """Count how many query concepts appear in the normalized chunk text/chapter."""
    matched_concepts = 0
    chapter_hits = 0
    matched_terms: list[str] = []

    for variants in concepts:
        hit_variant = None
        for var in variants:
            if var in norm_text or var in norm_chapter:
                hit_variant = var
                break
        if hit_variant:
            matched_concepts += 1
            matched_terms.append(hit_variant)
            if any(var in norm_chapter for var in variants):
                chapter_hits += 1

    return matched_concepts, chapter_hits, matched_terms


class TextbookRetriever:
    """Offline SQLite FTS5 retriever for Class 6-8 Kannada Science textbooks."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH, min_score: float = DEFAULT_MIN_SCORE) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Retrieval database not found at {self.db_path}. "
                "Run scripts/build_retriever.py first."
            )
        self.min_score = min_score
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        """Close the SQLite connection."""
        self.conn.close()

    def __enter__(self) -> "TextbookRetriever":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def search(
        self,
        query: str,
        top_k: int = 5,
        class_filter: str | None = None,
        min_score: float | None = None,
    ) -> dict:
        """Retrieve up to top_k relevant textbook chunks or abstain if out of scope."""
        t0 = time.monotonic()
        threshold = self.min_score if min_score is None else min_score
        top_k = max(1, min(int(top_k), 10))

        concepts = build_query_concepts(query)
        if not concepts:
            return {
                "query": query,
                "found": False,
                "abstention_reason": "No meaningful science keywords found in query.",
                "latency_ms": round((time.monotonic() - t0) * 1000, 2),
                "top_score": 0.0,
                "results": [],
            }

        fts_expr = build_fts_match_clause(concepts)
        if not fts_expr:
            return {
                "query": query,
                "found": False,
                "abstention_reason": "Empty FTS search expression after normalization.",
                "latency_ms": round((time.monotonic() - t0) * 1000, 2),
                "top_score": 0.0,
                "results": [],
            }

        # Normalize optional class filter ('6' -> 'class6')
        normalized_class: str | None = None
        if class_filter:
            digits = re.search(r"\d+", class_filter)
            normalized_class = f"class{digits.group(0)}" if digits else class_filter.strip().lower()

        sql = """
            SELECT
                c.chunk_id,
                c.class,
                c.subject,
                c.textbook,
                c.part,
                c.chapter,
                c.page_numbers,
                c.page_start,
                c.page_end,
                c.word_count,
                c.text,
                c.search_text,
                bm25(chunks_fts, 1.0, 2.0) AS bm25_raw
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
        """
        params: list[object] = [fts_expr]
        if normalized_class:
            sql += " AND c.class = ?"
            params.append(normalized_class)
        sql += " ORDER BY bm25_raw ASC LIMIT ?"
        params.append(max(25, top_k * 5))

        rows = self.conn.execute(sql, params).fetchall()
        source_mode = "fts5_bm25"

        # Trigram fuzzy fallback only if FTS5 word search found zero candidates
        if not rows:
            trigram_terms = [
                escape_fts_token(var)
                for variants in concepts
                for var in variants
                if len(var) >= 3
            ]
            if trigram_terms:
                tri_sql = """
                    SELECT
                        c.chunk_id,
                        c.class,
                        c.subject,
                        c.textbook,
                        c.part,
                        c.chapter,
                        c.page_numbers,
                        c.page_start,
                        c.page_end,
                        c.word_count,
                        c.text,
                        c.search_text,
                        bm25(chunks_trigram) AS bm25_raw
                    FROM chunks_trigram
                    JOIN chunks c ON c.id = chunks_trigram.rowid
                    WHERE chunks_trigram MATCH ?
                """
                tri_params: list[object] = [" OR ".join(trigram_terms)]
                if normalized_class:
                    tri_sql += " AND c.class = ?"
                    tri_params.append(normalized_class)
                tri_sql += " ORDER BY bm25_raw ASC LIMIT ?"
                tri_params.append(max(15, top_k * 3))
                try:
                    rows = self.conn.execute(tri_sql, tri_params).fetchall()
                    source_mode = "trigram_fallback"
                except sqlite3.OperationalError:
                    rows = []

        scored_candidates: list[dict] = []
        total_concepts = len(concepts)

        for row in rows:
            bm25_pos = max(0.0, -float(row["bm25_raw"]))
            norm_chapter = normalize_kannada_for_search(str(row["chapter"]))
            matched_cnt, chapter_hits, matched_terms = count_concept_hits(
                concepts, str(row["search_text"]), norm_chapter
            )
            if matched_cnt == 0:
                continue

            coverage = matched_cnt / total_concepts
            # Transparent combined relevance score:
            # - BM25 magnitude (capped contribution so long queries don't explode)
            # - Query concept coverage (0..3.0)
            # - Chapter title match bonus (0.75 per matched chapter concept, up to 1.5)
            # - Slight discount if retrieved only via fuzzy trigram fallback
            base_score = min(bm25_pos, 15.0) * 0.45 + (coverage * 3.0) + min(chapter_hits * 0.75, 1.5)
            if source_mode == "trigram_fallback":
                base_score *= 0.65

            scored_candidates.append(
                {
                    "chunk_id": row["chunk_id"],
                    "class": row["class"],
                    "subject": row["subject"],
                    "textbook": row["textbook"],
                    "part": row["part"],
                    "chapter": row["chapter"],
                    "page_numbers": json.loads(row["page_numbers"]),
                    "page_start": row["page_start"],
                    "page_end": row["page_end"],
                    "word_count": row["word_count"],
                    "score": round(base_score, 4),
                    "bm25_score": round(bm25_pos, 4),
                    "concept_coverage": round(coverage, 3),
                    "matched_terms": matched_terms,
                    "match_mode": source_mode,
                    "text": row["text"],
                }
            )

        scored_candidates.sort(key=lambda item: item["score"], reverse=True)
        top_results = scored_candidates[:top_k]
        top_score = top_results[0]["score"] if top_results else 0.0

        # Strict abstention gate: refuse if nothing matched or score is below calibrated threshold
        if not top_results or top_score < threshold:
            return {
                "query": query,
                "found": False,
                "abstention_reason": (
                    "No textbook passage met the calibrated relevance threshold "
                    f"(top_score={top_score:.4f} < {threshold:.4f})."
                ),
                "message_kn": "ಈ ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಮಾಹಿತಿ 6, 7 ಮತ್ತು 8ನೇ ತರಗತಿಯ ವಿಜ್ಞಾನ ಪಠ್ಯಪುಸ್ತಕಗಳಲ್ಲಿ ಕಂಡುಬಂದಿಲ್ಲ.",
                "latency_ms": round((time.monotonic() - t0) * 1000, 2),
                "top_score": top_score,
                "results": [],
            }

        # Filter any weak tail passages that fall far below both threshold and top result
        filtered_results = [
            r for r in top_results if r["score"] >= max(threshold * 0.6, top_score * 0.45)
        ]

        return {
            "query": query,
            "found": True,
            "abstention_reason": None,
            "latency_ms": round((time.monotonic() - t0) * 1000, 2),
            "top_score": top_score,
            "results": filtered_results,
        }


def main() -> int:
    """CLI entry point for querying the offline Kannada Science textbook index."""
    parser = argparse.ArgumentParser(description="Search Class 6-8 Kannada Science textbooks.")
    parser.add_argument("query", help="Question in Kannada, English, or mixed language.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of passages to return (1-5).")
    parser.add_argument("--class", dest="class_filter", help="Optional class filter (6, 7, or 8).")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite index DB.")
    parser.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help="Minimum relevance score threshold.",
    )
    args = parser.parse_args()

    with TextbookRetriever(db_path=args.db, min_score=args.min_score) as retriever:
        response = retriever.search(
            query=args.query,
            top_k=args.top_k,
            class_filter=args.class_filter,
        )

    print(json.dumps(response, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
