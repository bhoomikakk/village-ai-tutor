#!/usr/bin/env python3
"""Phase 4.4 Expanded Improvement & Validation Benchmark.

Re-runs all 19 baseline Phase 4.3 questions PLUS 12 additional in-scope
questions (Kannada, English, Mixed) and 12 additional out-of-scope/unanswerable
questions (43 total), evaluating:
- Retrieval & found rate
- Verified SQLite citation accuracy
- Multi-entity answer completeness & activity/homework exclusion
- Exact verbatim grounding & zero foreign Indic script leakage
- OCR anomaly review flags (without modifying source wording)
- Out-of-scope abstention rate
- Response time (ms) and peak RAM (MiB)
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from eval_extractive import (
    TARGET_IDS as BASELINE_19_IDS,
    check_citation_accuracy,
    has_indic_script_leak,
    percentile,
    read_memory_mb,
    verify_verbatim_grounding,
)
from extractive_tutor import (
    DEFAULT_DB_PATH,
    ExtractiveTextbookTutor,
    is_activity_or_homework_sentence,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
from retrieve_textbook import normalize_kannada_for_search  # noqa: E402


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent
EVAL_JSON = PROJECT_ROOT / "data" / "eval" / "retrieval_eval.json"
REPORT_PATH = EXPERIMENT_DIR / "phase4_4_report.json"

# 8 additional verified benchmark queries from retrieval_eval.json + 4 fresh chapter queries = 12 in-scope
EXISTING_EXTRA_IN_SCOPE_IDS = [
    "kn_c6_03",
    "kn_c7_03",
    "kn_c7_05",
    "kn_c8_02",
    "en_03",
    "en_06",
    "en_08",
    "mix_05",
    "mix_06",
]

# 3 unused out-of-scope queries from retrieval_eval.json
EXISTING_EXTRA_OOS_IDS = [
    "neg_03",
    "neg_05",
    "neg_06",
]

FRESH_EXTRA_IN_SCOPE = [
    {
        "id": "p44_en_circuit",
        "type": "english",
        "query": "What is an electric circuit and how does a battery work?",
        "class_filter": None,
        "expected_textbook": "7th Kannada Science Part - 1",
        "expected_chapter": "ಅಧ್ಯಾಯ 3: ವಿದ್ಯುಚ್ಛಕ್ತಿ: ಮಂಡಲಗಳು ಮತ್ತು ಅದರ ಘಟಕಗಳು",
        "expected_pages": list(range(47, 67)),
    },
    {
        "id": "p44_kn_eclipse",
        "type": "kannada",
        "query": "ಸೂರ್ಯ ಗ್ರಹಣ ಮತ್ತು ಚಂದ್ರ ಗ್ರಹಣ ಹೇಗೆ ಉಂಟಾಗುತ್ತದೆ?",
        "class_filter": None,
        "expected_textbook": "7th Kannada Science Part - 2",
        "expected_chapter": "ಅಧ್ಯಾಯ 12: ಭೂಮಿ, ಚಂದ್ರ ಮತ್ತು ಸೂರ್ಯ",
        "expected_pages": list(range(111, 134)),
    },
    {
        "id": "p44_mix_constellation",
        "type": "mixed",
        "query": "ರಾತ್ರಿ ಆಕಾಶದಲ್ಲಿ star ಮತ್ತು constellation ಹೇಗೆ ಕಾಣುತ್ತವೆ?",
        "class_filter": None,
        "expected_textbook": "6th Kannada Science Part - 2",
        "expected_chapter": "ಅಧ್ಯಾಯ 12: ಭೂಮಿಯಿಂದ ಆಚೆಗೆ",
        "expected_pages": list(range(118, 144)),
    },
]

FRESH_EXTRA_OUT_OF_SCOPE = [
    {
        "id": "p44_neg_cricket",
        "type": "out_of_scope",
        "query": "ಕ್ರಿಕೆಟ್ ಮ್ಯಾಚ್ ಯಾರು ಗೆದ್ದರು?",
        "class_filter": None,
    },
    {
        "id": "p44_neg_gold_price",
        "type": "out_of_scope",
        "query": "ಚಿನ್ನದ ಇಂದಿನ ಮಾರುಕಟ್ಟೆ ಬೆಲೆ ಎಷ್ಟು?",
        "class_filter": None,
    },
    {
        "id": "p44_neg_metro",
        "type": "out_of_scope",
        "query": "ಬೆಂಗಳೂರು ಮೆಟ್ರೋ ಟಿಕೆಟ್ ದರ ಮತ್ತು ಸಮಯ ತಿಳಿಸಿ",
        "class_filter": None,
    },
    {
        "id": "p44_neg_python_ml",
        "type": "out_of_scope",
        "query": "How to train a convolutional neural network in PyTorch?",
        "class_filter": None,
    },
    {
        "id": "p44_neg_constitution",
        "type": "out_of_scope",
        "query": "Who wrote the Indian Constitution and what is Article 370?",
        "class_filter": None,
    },
    {
        "id": "p44_neg_tax",
        "type": "out_of_scope",
        "query": "Income tax filing deadline ಮತ್ತು GST rate ಎಷ್ಟು?",
        "class_filter": None,
    },
    {
        "id": "p44_neg_recipe_sambar",
        "type": "out_of_scope",
        "query": "ಮಸಾಲೆ ದೋಸೆ ಮತ್ತು ಸಾಂಬಾರ್ ಮಾಡುವ ವಿಧಾನ ಹೇಳಿ",
        "class_filter": None,
    },
    {
        "id": "p44_neg_smartphone",
        "type": "out_of_scope",
        "query": "Best smartphone under 15000 rupees in India ಯಾವುದು?",
        "class_filter": None,
    },
    {
        "id": "p44_neg_stock",
        "type": "out_of_scope",
        "query": "Nifty 50 stock market share price today predict ಮಾಡಿ",
        "class_filter": None,
    },
]

# Required concept groups (normalized Kannada stems) for multi-entity completeness verification.
COMPLETENESS_EXPECTATIONS: dict[str, list[list[str]]] = {
    "kn_c6_01": [["ತಾಯಿಬೇರು", "ತಾಯಿಬೇರ"], ["ತಂತುಬೇರು"]],
    "en_05": [["ತಾಯಿಬೇರು", "ತಾಯಿಬೇರ"], ["ತಂತುಬೇರು"]],
    "kn_c7_02": [["ಕುಟ್ಯತೆ"], ["ಬಿಧುರತೆ"]],
    "en_02": [["ಕುಟ್ಯತೆ"], ["ಬಿಧುರತೆ"]],
    "kn_c7_07": [["ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ"], ["ಕ್ಲೋರೋಫಿಲ್", "ಕ್ಷೋರೋಫಿಲ್"]],
    "en_01": [["ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ"], ["ಕ್ಲೋರೋಫಿಲ್", "ಕ್ಷೋರೋಫಿಲ್"]],
    "en_07": [["ದ್ರಾವ್ಯ"], ["ದ್ರಾವಕ"], ["ದ್ರಾವಣ"]],
    "mix_03": [["ಆಮ್ಲ", "ಆಮ್ಲೀಯ"], ["ಪ್ರತ್ಯಾಮ್ಲ", "ಪ್ರತ್ಯಾಮ್ಲೀಯ"], ["ಲಿಟ್ಮಸ್"]],
    "mix_04": [["ಪೀನ ದರ್ಪಣ"], ["ನಿಮ್ನ ದರ್ಪಣ"]],
    "mix_07": [["ಧಾತು"], ["ಸಂಯುಕ್ತ"], ["ಮಿಶ್ರಣ"]],
    "mix_05": [["ಧ್ರುವ"], ["ಕಾಂತ"]],
    "mix_06": [["ಬ್ಯಾಕ್ಟೀರಿಯಾ"], ["ವೈರಸ್"]],
    "p44_kn_eclipse": [["ಸೂರ್ಯ", "ಗ್ರಹಣ"], ["ಚಂದ್ರ"]],
}


def check_completeness(qid: str, answer_text: str) -> tuple[bool, list[str]]:
    """Verify multi-entity queries cover every requested entity group."""
    groups = COMPLETENESS_EXPECTATIONS.get(qid)
    norm = normalize_kannada_for_search(answer_text)
    if not groups:
        return bool(norm.strip()), []
    missing: list[str] = []
    for grp in groups:
        if not any(term in norm for term in grp):
            missing.append(grp[0])
    return len(missing) == 0, missing


def check_no_activity_sentences(res: dict) -> bool:
    """Confirm no returned sentence matches activity/homework prompt patterns."""
    for item in res.get("extracted_sentences") or []:
        if is_activity_or_homework_sentence(item["sentence"]):
            return False
    return True


def main() -> int:
    """Run Phase 4.4 validation suite and write phase4_4_report.json."""
    all_items = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in all_items}

    baseline_items = [{**by_id[qid], "suite": "baseline_19"} for qid in BASELINE_19_IDS]
    extra_in_scope = [{**by_id[qid], "suite": "phase4_4_extra"} for qid in EXISTING_EXTRA_IN_SCOPE_IDS] + [
        {**item, "suite": "phase4_4_extra"} for item in FRESH_EXTRA_IN_SCOPE
    ]
    extra_oos = [{**by_id[qid], "suite": "phase4_4_extra"} for qid in EXISTING_EXTRA_OOS_IDS] + [
        {**item, "suite": "phase4_4_extra"} for item in FRESH_EXTRA_OUT_OF_SCOPE
    ]

    eval_items = baseline_items + extra_in_scope + extra_oos
    conn = sqlite3.connect(str(DEFAULT_DB_PATH))

    latencies: list[float] = []
    results: list[dict] = []

    pos_total = 0
    pos_found = 0
    citation_ok_cnt = 0
    completeness_ok_cnt = 0
    no_activity_ok_cnt = 0
    verbatim_ok_cnt = 0
    zero_leak_cnt = 0
    neg_total = 0
    neg_rejected = 0
    ocr_flagged_queries = 0
    ocr_flag_code_counts: dict[str, int] = {}
    by_type: dict[str, dict[str, int]] = {}

    try:
        with ExtractiveTextbookTutor() as tutor:
            for item in eval_items:
                qid = item["id"]
                qtype = item["type"]
                res = tutor.answer_question(
                    query=item["query"],
                    class_filter=item.get("class_filter"),
                )
                latencies.append(float(res["latency_ms"]["total"]))

                if qtype == "out_of_scope":
                    neg_total += 1
                    rejected = not res["found"] and len(res["citations"]) == 0
                    if rejected:
                        neg_rejected += 1
                    results.append(
                        {
                            "id": qid,
                            "suite": item["suite"],
                            "type": qtype,
                            "query": item["query"],
                            "found": res["found"],
                            "rejected_correctly": rejected,
                            "abstention_reason": res.get("abstention_reason"),
                            "retrieval_top_score": res.get("retrieval_top_score"),
                            "answer_text": res["answer_text"],
                            "latency_ms": res["latency_ms"],
                        }
                    )
                    continue

                pos_total += 1
                by_type.setdefault(
                    qtype,
                    {
                        "total": 0,
                        "found": 0,
                        "citation_ok": 0,
                        "complete_ok": 0,
                        "no_activity_ok": 0,
                        "verbatim_ok": 0,
                    },
                )
                by_type[qtype]["total"] += 1

                found_ok = bool(res["found"])
                cite_ok = check_citation_accuracy(res, item) if found_ok else False
                complete_ok, missing_entities = (
                    check_completeness(qid, res["answer_text"]) if found_ok else (False, ["not_found"])
                )
                no_act_ok = check_no_activity_sentences(res) if found_ok else False
                verb_ok = verify_verbatim_grounding(conn, res) if found_ok else False
                leaks = has_indic_script_leak(res["answer_text"])

                if found_ok:
                    pos_found += 1
                    by_type[qtype]["found"] += 1
                if cite_ok:
                    citation_ok_cnt += 1
                    by_type[qtype]["citation_ok"] += 1
                if complete_ok:
                    completeness_ok_cnt += 1
                    by_type[qtype]["complete_ok"] += 1
                if no_act_ok:
                    no_activity_ok_cnt += 1
                    by_type[qtype]["no_activity_ok"] += 1
                if verb_ok:
                    verbatim_ok_cnt += 1
                    by_type[qtype]["verbatim_ok"] += 1
                if not leaks:
                    zero_leak_cnt += 1

                if res.get("ocr_review_needed"):
                    ocr_flagged_queries += 1
                    for sent in res.get("extracted_sentences") or []:
                        for fl in sent.get("ocr_flags") or []:
                            code = fl["code"]
                            ocr_flag_code_counts[code] = ocr_flag_code_counts.get(code, 0) + 1

                results.append(
                    {
                        "id": qid,
                        "suite": item["suite"],
                        "type": qtype,
                        "query": item["query"],
                        "found": found_ok,
                        "citation_correct": cite_ok,
                        "answer_complete": complete_ok,
                        "missing_entities": missing_entities,
                        "no_activity_instructions": no_act_ok,
                        "verbatim_grounded": verb_ok,
                        "script_leaks": leaks,
                        "ocr_review_needed": res.get("ocr_review_needed", False),
                        "ocr_review_count": res.get("ocr_review_count", 0),
                        "expected": {
                            "textbook": item["expected_textbook"],
                            "chapter": item["expected_chapter"],
                            "pages": item["expected_pages"],
                        },
                        "answer_text": res["answer_text"],
                        "extracted_sentences": res.get("extracted_sentences", []),
                        "formatted_citations": res.get("formatted_citations", []),
                        "citations": res.get("citations", []),
                        "latency_ms": res["latency_ms"],
                    }
                )
    finally:
        conn.close()

    report = {
        "total_questions": len(eval_items),
        "baseline_questions": len(baseline_items),
        "additional_questions": len(extra_in_scope) + len(extra_oos),
        "positive_questions": pos_total,
        "negative_questions": neg_total,
        "summary_metrics": {
            "in_scope_found_rate": round(pos_found / pos_total, 4),
            "citation_accuracy": round(citation_ok_cnt / pos_total, 4),
            "answer_completeness_rate": round(completeness_ok_cnt / pos_total, 4),
            "no_activity_leak_rate": round(no_activity_ok_cnt / pos_total, 4),
            "verbatim_grounding_rate": round(verbatim_ok_cnt / pos_total, 4),
            "zero_script_leak_rate": round(zero_leak_cnt / pos_total, 4),
            "negative_rejection_rate": round(neg_rejected / neg_total, 4),
            "counts": {
                "found": f"{pos_found}/{pos_total}",
                "citation_correct": f"{citation_ok_cnt}/{pos_total}",
                "answer_complete": f"{completeness_ok_cnt}/{pos_total}",
                "no_activity_instructions": f"{no_activity_ok_cnt}/{pos_total}",
                "verbatim_grounded": f"{verbatim_ok_cnt}/{pos_total}",
                "zero_script_leak": f"{zero_leak_cnt}/{pos_total}",
                "negative_rejected": f"{neg_rejected}/{neg_total}",
            },
        },
        "ocr_review_summary": {
            "queries_with_ocr_flags": f"{ocr_flagged_queries}/{pos_total}",
            "flag_code_counts": ocr_flag_code_counts,
        },
        "by_query_type": by_type,
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2),
            "p95": round(percentile(latencies, 95), 2),
            "max": round(max(latencies), 2),
        },
        "memory_mb": read_memory_mb(),
        "results": results,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["summary_metrics"], indent=2, ensure_ascii=False))
    print("OCR review:", json.dumps(report["ocr_review_summary"], indent=2, ensure_ascii=False))
    print("By type:", json.dumps(by_type, indent=2, ensure_ascii=False))
    print("Latency (ms):", report["latency_ms"])
    print("Memory (MiB):", report["memory_mb"])
    print(f"Saved Phase 4.4 report to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
