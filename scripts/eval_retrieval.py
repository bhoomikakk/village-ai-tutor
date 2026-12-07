#!/usr/bin/env python3
"""Evaluate the offline Kannada textbook retrieval system on 42 questions.

Measures Hit@1, Hit@3, Hit@5, Mean Reciprocal Rank (MRR), negative rejection
rate for out-of-scope queries, query latency, and process memory usage.
Supports --calibrate to inspect raw positive vs negative scores before
selecting an abstention threshold.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from retrieve_textbook import DEFAULT_DB_PATH, DEFAULT_MIN_SCORE, TextbookRetriever


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "retrieval_eval.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "eval_report.json"


def read_process_memory_mb() -> dict[str, float]:
    """Read current and peak resident set size (RSS) from /proc/self/status."""
    stats: dict[str, float] = {}
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return stats
    for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, val = line.split(":", 1)
            kb = int(val.strip().split()[0])
            stats[key] = round(kb / 1024.0, 2)
    return stats


def is_expected_match(result: dict, item: dict) -> bool:
    """Return True if a retrieved chunk matches expected textbook, chapter, and pages."""
    if result["textbook"] != item["expected_textbook"]:
        return False
    if result["chapter"] != item["expected_chapter"]:
        return False
    exp_pages = set(item.get("expected_pages") or [])
    if exp_pages:
        got_pages = set(result.get("page_numbers") or [])
        return bool(exp_pages & got_pages)
    return True


def percentile(values: list[float], pct: float) -> float:
    """Compute a linear percentile on a non-empty list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil((pct / 100.0) * len(ordered)) - 1
    idx = max(0, min(idx, len(ordered) - 1))
    return ordered[idx]


def run_evaluation(
    eval_path: Path,
    db_path: Path,
    min_score: float,
    calibrate: bool,
) -> dict:
    """Run all benchmark queries and compute retrieval + abstention metrics."""
    questions = json.loads(eval_path.read_text(encoding="utf-8"))
    active_threshold = 0.0 if calibrate else min_score

    positives = [q for q in questions if q["type"] != "out_of_scope"]
    negatives = [q for q in questions if q["type"] == "out_of_scope"]

    hit1 = 0
    hit3 = 0
    hit5 = 0
    mrr_sum = 0.0
    latencies_ms: list[float] = []
    per_type_stats: dict[str, dict[str, int]] = {}
    pos_scores: list[dict] = []
    neg_scores: list[dict] = []
    missed_cases: list[dict] = []
    false_positives: list[dict] = []
    rejected_negatives = 0

    with TextbookRetriever(db_path=db_path, min_score=active_threshold) as retriever:
        for item in positives:
            qtype = item["type"]
            per_type_stats.setdefault(qtype, {"total": 0, "hit1": 0, "hit3": 0, "hit5": 0})
            per_type_stats[qtype]["total"] += 1

            resp = retriever.search(
                query=item["query"],
                top_k=5,
                class_filter=item.get("class_filter"),
                min_score=active_threshold,
            )
            latencies_ms.append(float(resp["latency_ms"]))
            results = resp["results"]

            first_rank: int | None = None
            for idx, res in enumerate(results, start=1):
                if is_expected_match(res, item):
                    first_rank = idx
                    break

            if first_rank is not None:
                mrr_sum += 1.0 / first_rank
                if first_rank <= 1:
                    hit1 += 1
                    per_type_stats[qtype]["hit1"] += 1
                if first_rank <= 3:
                    hit3 += 1
                    per_type_stats[qtype]["hit3"] += 1
                if first_rank <= 5:
                    hit5 += 1
                    per_type_stats[qtype]["hit5"] += 1
            else:
                missed_cases.append(
                    {
                        "id": item["id"],
                        "type": qtype,
                        "query": item["query"],
                        "found": resp["found"],
                        "top_score": resp["top_score"],
                        "expected": f"{item['expected_textbook']} | {item['expected_chapter']} | {item['expected_pages']}",
                        "got_top3": [
                            f"{r['chunk_id']} ({r['score']}) {r['chapter']} pp.{r['page_numbers']}"
                            for r in results[:3]
                        ],
                    }
                )

            pos_scores.append(
                {
                    "id": item["id"],
                    "type": qtype,
                    "top_score": resp["top_score"],
                    "first_rank": first_rank,
                }
            )

        for item in negatives:
            resp = retriever.search(
                query=item["query"],
                top_k=5,
                class_filter=item.get("class_filter"),
                min_score=active_threshold,
            )
            latencies_ms.append(float(resp["latency_ms"]))
            neg_scores.append(
                {
                    "id": item["id"],
                    "query": item["query"],
                    "found": resp["found"],
                    "top_score": resp["top_score"],
                    "top_chunk": resp["results"][0]["chunk_id"] if resp["results"] else None,
                    "matched_terms": resp["results"][0]["matched_terms"] if resp["results"] else [],
                }
            )
            if not resp["found"]:
                rejected_negatives += 1
            else:
                false_positives.append(neg_scores[-1])

    mem_mb = read_process_memory_mb()
    n_pos = len(positives)
    n_neg = len(negatives)

    report = {
        "eval_file": str(eval_path),
        "db_path": str(db_path),
        "calibrate_mode": calibrate,
        "min_score_threshold": active_threshold,
        "total_questions": len(questions),
        "positive_questions": n_pos,
        "negative_questions": n_neg,
        "metrics": {
            "hit_at_1": round(hit1 / n_pos, 4) if n_pos else 0.0,
            "hit_at_3": round(hit3 / n_pos, 4) if n_pos else 0.0,
            "hit_at_5": round(hit5 / n_pos, 4) if n_pos else 0.0,
            "hit_counts": {"hit1": hit1, "hit3": hit3, "hit5": hit5, "total": n_pos},
            "mrr": round(mrr_sum / n_pos, 4) if n_pos else 0.0,
            "negative_rejection_rate": round(rejected_negatives / n_neg, 4) if n_neg else 0.0,
            "negative_rejected_count": f"{rejected_negatives}/{n_neg}",
        },
        "by_query_type": {
            k: {
                **v,
                "hit1_rate": round(v["hit1"] / v["total"], 4),
                "hit3_rate": round(v["hit3"] / v["total"], 4),
                "hit5_rate": round(v["hit5"] / v["total"], 4),
            }
            for k, v in per_type_stats.items()
        },
        "latency_ms": {
            "avg": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
            "p95": round(percentile(latencies_ms, 95), 2),
            "max": round(max(latencies_ms), 2) if latencies_ms else 0.0,
        },
        "memory_mb": mem_mb,
        "positive_score_range": {
            "min": min((p["top_score"] for p in pos_scores), default=0.0),
            "max": max((p["top_score"] for p in pos_scores), default=0.0),
        },
        "negative_score_range": {
            "min": min((n["top_score"] for n in neg_scores), default=0.0),
            "max": max((n["top_score"] for n in neg_scores), default=0.0),
        },
        "missed_positive_cases": missed_cases,
        "negative_details": neg_scores,
        "false_positives": false_positives,
    }
    return report


def main() -> int:
    """CLI entry point for retrieval evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate offline Kannada textbook retrieval.")
    parser.add_argument("--eval", default=str(DEFAULT_EVAL_PATH), help="Evaluation JSON path.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite retrieval DB path.")
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="Output JSON report path.")
    parser.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help="Relevance threshold for abstention.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run with threshold=0.0 to inspect positive vs negative score ranges.",
    )
    args = parser.parse_args()

    report = run_evaluation(
        eval_path=Path(args.eval),
        db_path=Path(args.db),
        min_score=args.min_score,
        calibrate=args.calibrate,
    )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
