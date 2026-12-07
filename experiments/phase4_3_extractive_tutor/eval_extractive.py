#!/usr/bin/env python3
"""Evaluate the Phase 4.3 Extractive Kannada Textbook Tutor.

Tests 19 verified questions (5 Kannada, 5 English, 5 Mixed, 4 Out-of-Scope)
from data/eval/retrieval_eval.json (read-only), verifying:
- Retrieval & citation correctness (expected textbook, chapter, page overlap)
- Exact verbatim preservation (extracted sentences are exact substrings of DB chunks)
- Absence of non-Kannada Indic script leakage
- Out-of-scope abstention rate
- Response time (ms) and memory usage (MiB)
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

from extractive_tutor import DEFAULT_DB_PATH, ExtractiveTextbookTutor


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent
EVAL_JSON = PROJECT_ROOT / "data" / "eval" / "retrieval_eval.json"
REPORT_PATH = EXPERIMENT_DIR / "eval_report.json"

TARGET_IDS = [
    # 5 core Kannada questions across Classes 6, 7, 8
    "kn_c6_01",
    "kn_c6_06",
    "kn_c7_02",
    "kn_c7_07",
    "kn_c8_03",
    # 5 English science questions
    "en_01",
    "en_02",
    "en_04",
    "en_05",
    "en_07",
    # 5 Mixed Kannada-English science questions
    "mix_01",
    "mix_02",
    "mix_03",
    "mix_04",
    "mix_07",
    # 4 Out-of-scope negative questions (English, Kannada, Mixed)
    "neg_01",
    "neg_02",
    "neg_04",
    "neg_07",
]


def read_memory_mb() -> dict[str, float]:
    """Read current and peak resident memory (MiB) from /proc/self/status."""
    stats: dict[str, float] = {}
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, val = line.split(":", 1)
                stats[key] = round(int(val.strip().split()[0]) / 1024.0, 2)
    return stats


def percentile(values: list[float], pct: float) -> float:
    """Compute linear percentile for latency reporting."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(math.ceil((pct / 100.0) * len(ordered)) - 1, len(ordered) - 1))
    return ordered[idx]


def has_indic_script_leak(text: str) -> list[str]:
    """Return any Telugu/Devanagari/Tamil/Malayalam/Bengali/Gujarati characters."""
    leaked: list[str] = []
    for ch in text:
        cp = ord(ch)
        if (
            (0x0900 <= cp <= 0x097F)
            or (0x0980 <= cp <= 0x09FF)
            or (0x0A80 <= cp <= 0x0AFF)
            or (0x0B80 <= cp <= 0x0BFF)
            or (0x0C00 <= cp <= 0x0C7F)
            or (0x0D00 <= cp <= 0x0D7F)
        ):
            leaked.append(ch)
    return sorted(set(leaked))


def verify_verbatim_grounding(conn: sqlite3.Connection, res: dict) -> bool:
    """Confirm every extracted sentence is an exact substring of its cited DB chunk."""
    for item in res.get("extracted_sentences") or []:
        row = conn.execute(
            "SELECT text FROM chunks WHERE chunk_id = ?",
            (item["chunk_id"],),
        ).fetchone()
        if not row or item["sentence"] not in row[0]:
            return False
    return True


def check_citation_accuracy(res: dict, expected: dict) -> bool:
    """Verify at least one returned citation matches expected textbook, chapter, and pages."""
    exp_pages = set(expected.get("expected_pages") or [])
    for cite in res.get("citations") or []:
        if cite["textbook"] != expected["expected_textbook"]:
            continue
        if cite["chapter"] != expected["expected_chapter"]:
            continue
        if not exp_pages or (exp_pages & set(cite["page_numbers"])):
            return True
    return False


def main() -> int:
    """Run Phase 4.3 evaluation and save detailed JSON report."""
    all_items = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in all_items}
    eval_items = [by_id[qid] for qid in TARGET_IDS]

    conn = sqlite3.connect(str(DEFAULT_DB_PATH))
    latencies: list[float] = []
    per_item_results: list[dict] = []

    pos_total = 0
    pos_found = 0
    citation_correct = 0
    verbatim_all_ok = 0
    zero_leak_count = 0
    neg_total = 0
    neg_rejected = 0
    by_type: dict[str, dict[str, int]] = {}

    try:
        with ExtractiveTextbookTutor() as tutor:
            for item in eval_items:
                qtype = item["type"]
                res = tutor.answer_question(
                    query=item["query"],
                    class_filter=item.get("class_filter"),
                )
                total_ms = float(res["latency_ms"]["total"])
                latencies.append(total_ms)

                if qtype == "out_of_scope":
                    neg_total += 1
                    rejected = not res["found"] and len(res["citations"]) == 0
                    if rejected:
                        neg_rejected += 1
                    per_item_results.append(
                        {
                            "id": item["id"],
                            "type": qtype,
                            "query": item["query"],
                            "found": res["found"],
                            "rejected_correctly": rejected,
                            "answer_text": res["answer_text"],
                            "citations": res["citations"],
                            "latency_ms": res["latency_ms"],
                        }
                    )
                else:
                    pos_total += 1
                    by_type.setdefault(
                        qtype, {"total": 0, "found": 0, "citation_ok": 0, "verbatim_ok": 0}
                    )
                    by_type[qtype]["total"] += 1

                    found_ok = bool(res["found"])
                    cite_ok = check_citation_accuracy(res, item) if found_ok else False
                    verbatim_ok = verify_verbatim_grounding(conn, res) if found_ok else False
                    leaks = has_indic_script_leak(res["answer_text"])

                    if found_ok:
                        pos_found += 1
                        by_type[qtype]["found"] += 1
                    if cite_ok:
                        citation_correct += 1
                        by_type[qtype]["citation_ok"] += 1
                    if verbatim_ok:
                        verbatim_all_ok += 1
                        by_type[qtype]["verbatim_ok"] += 1
                    if not leaks:
                        zero_leak_count += 1

                    per_item_results.append(
                        {
                            "id": item["id"],
                            "type": qtype,
                            "query": item["query"],
                            "found": found_ok,
                            "citation_correct": cite_ok,
                            "verbatim_grounded": verbatim_ok,
                            "script_leaks": leaks,
                            "expected": {
                                "textbook": item["expected_textbook"],
                                "chapter": item["expected_chapter"],
                                "pages": item["expected_pages"],
                            },
                            "answer_text": res["answer_text"],
                            "formatted_citations": res["formatted_citations"],
                            "citations": res["citations"],
                            "latency_ms": res["latency_ms"],
                        }
                    )
    finally:
        conn.close()

    report = {
        "total_questions": len(eval_items),
        "positive_questions": pos_total,
        "negative_questions": neg_total,
        "summary_metrics": {
            "in_scope_found_rate": round(pos_found / pos_total, 4) if pos_total else 0.0,
            "citation_accuracy": round(citation_correct / pos_total, 4) if pos_total else 0.0,
            "verbatim_grounding_rate": round(verbatim_all_ok / pos_total, 4) if pos_total else 0.0,
            "zero_script_leak_rate": round(zero_leak_count / pos_total, 4) if pos_total else 0.0,
            "negative_rejection_rate": round(neg_rejected / neg_total, 4) if neg_total else 0.0,
            "counts": {
                "found": f"{pos_found}/{pos_total}",
                "citation_correct": f"{citation_correct}/{pos_total}",
                "verbatim_grounded": f"{verbatim_all_ok}/{pos_total}",
                "zero_script_leak": f"{zero_leak_count}/{pos_total}",
                "negative_rejected": f"{neg_rejected}/{neg_total}",
            },
        },
        "by_query_type": by_type,
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p95": round(percentile(latencies, 95), 2),
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "memory_mb": read_memory_mb(),
        "results": per_item_results,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["summary_metrics"], indent=2, ensure_ascii=False))
    print("By type:", json.dumps(by_type, indent=2, ensure_ascii=False))
    print("Latency (ms):", report["latency_ms"])
    print("Memory (MiB):", report["memory_mb"])
    print(f"Saved detailed report to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
