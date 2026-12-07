#!/usr/bin/env python3
"""Build the offline SQLite FTS5 textbook retrieval index from processed chunks.

Reads data/processed/all_textbooks_chunks.jsonl (read-only), normalizes a
search-only copy of the Kannada text, configures FTS5 with Kannada Unicode
tokenchars so Kannada words remain whole, and builds data/retrieval/textbook_index.db
atomically without modifying data/ocr/ or data/processed/.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from retrieve_textbook import (
    DEFAULT_DB_PATH,
    KANNADA_TOKENCHARS,
    normalize_kannada_for_search,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "all_textbooks_chunks.jsonl"


def build_sqlite_index(chunks_path: Path, db_path: Path) -> dict:
    """Create the SQLite FTS5 database atomically and verify Kannada tokenization."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Processed chunks file not found: {chunks_path}")

    t0 = time.monotonic()
    chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not chunks:
        raise RuntimeError(f"No chunk records found in {chunks_path}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db_path = db_path.with_suffix(".db.tmp")
    if tmp_db_path.exists():
        tmp_db_path.unlink()

    conn = sqlite3.connect(str(tmp_db_path))
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")

        conn.execute(
            """
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
                class TEXT NOT NULL,
                subject TEXT NOT NULL,
                textbook TEXT NOT NULL,
                part TEXT NOT NULL,
                chapter TEXT NOT NULL,
                page_numbers TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                text TEXT NOT NULL,
                search_text TEXT NOT NULL,
                search_chapter TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_chunks_class ON chunks(class)")

        # Configure FTS5 unicode61 with Kannada block in tokenchars so vowel signs
        # and halants never break Kannada words apart.
        escaped_tokenchars = KANNADA_TOKENCHARS.replace("'", "''")
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                search_text,
                search_chapter,
                content='chunks',
                content_rowid='id',
                tokenize="unicode61 tokenchars '{escaped_tokenchars}'"
            )
            """
        )

        # Secondary trigram index for fuzzy fallback on minor OCR character noise.
        conn.execute(
            """
            CREATE VIRTUAL TABLE chunks_trigram USING fts5(
                search_text,
                content='chunks',
                content_rowid='id',
                tokenize='trigram'
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )

        for chunk in chunks:
            norm_text = normalize_kannada_for_search(str(chunk["text"]))
            norm_chapter = normalize_kannada_for_search(str(chunk["chapter"]))
            cur = conn.execute(
                """
                INSERT INTO chunks (
                    chunk_id, class, subject, textbook, part, chapter,
                    page_numbers, page_start, page_end, word_count, char_count,
                    text, search_text, search_chapter
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["chunk_id"],
                    chunk["class"],
                    chunk["subject"],
                    chunk["textbook"],
                    str(chunk["part"]),
                    chunk["chapter"],
                    json.dumps(chunk["page_numbers"]),
                    int(chunk["page_start"]),
                    int(chunk["page_end"]),
                    int(chunk["word_count"]),
                    int(chunk["char_count"]),
                    chunk["text"],
                    norm_text,
                    norm_chapter,
                ),
            )
            rowid = cur.lastrowid
            conn.execute(
                "INSERT INTO chunks_fts(rowid, search_text, search_chapter) VALUES (?, ?, ?)",
                (rowid, norm_text, norm_chapter),
            )
            conn.execute(
                "INSERT INTO chunks_trigram(rowid, search_text) VALUES (?, ?)",
                (rowid, norm_text),
            )

        # Verify intact Kannada tokens inside the FTS5 vocabulary
        conn.execute("CREATE VIRTUAL TABLE fts_vocab_check USING fts5vocab(chunks_fts, row)")
        vocab_count = conn.execute("SELECT COUNT(DISTINCT term) FROM fts_vocab_check").fetchone()[0]
        probe_terms = ["ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ", "ಸಂವಹನ", "ತಾಪಮಾಪಕ", "ಪ್ರೋಟೀನ್ಗಳು", "ಬ್ಯಾಟರಿಗಳು"]
        intact_checks = {}
        for term in probe_terms:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM fts_vocab_check WHERE term = ?",
                (term,),
            ).fetchone()[0]
            intact_checks[term] = cnt > 0
        conn.execute("DROP TABLE fts_vocab_check")

        built_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta_rows = [
            ("built_at", built_at),
            ("source_chunks_path", str(chunks_path)),
            ("chunks_count", str(len(chunks))),
            ("fts_distinct_terms", str(vocab_count)),
        ]
        conn.executemany("INSERT INTO index_meta(key, value) VALUES (?, ?)", meta_rows)
        conn.commit()
    finally:
        conn.close()

    tmp_db_path.replace(db_path)
    elapsed_ms = round((time.monotonic() - t0) * 1000, 1)
    db_size_bytes = db_path.stat().st_size

    return {
        "db_path": str(db_path),
        "chunks_indexed": len(chunks),
        "fts_distinct_terms": vocab_count,
        "intact_kannada_tokens_verified": intact_checks,
        "db_size_bytes": db_size_bytes,
        "build_time_ms": elapsed_ms,
    }


def main() -> int:
    """CLI entry point for building the SQLite retrieval database."""
    parser = argparse.ArgumentParser(description="Build SQLite FTS5 index for Kannada Science chunks.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS_PATH), help="Input chunks JSONL path.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Output SQLite DB path.")
    args = parser.parse_args()

    stats = build_sqlite_index(chunks_path=Path(args.chunks), db_path=Path(args.db))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
