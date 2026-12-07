#!/usr/bin/env python3
"""Controlled short-context RAG experiment using Gemma 3 1B IT + SQLite FTS5.

Compares three context-sizing strategies on the same 5 Class 6-8 Kannada
science questions (plus an out-of-scope abstention check):
1. full_chunk         : Top retrieved textbook chunk (~400 words)
2. relevant_paragraphs: Top 2-3 matching paragraphs/blocks (~100-160 words)
3. top_sentences      : Top 2-5 matching sentences (~40-90 words)

Preserves original textbook wording and SQLite citation metadata, reuses
existing Gemma 3 1B Q4_K_M + llama-server + TextbookRetriever, and writes
results separately to data/eval/short_context_experiment.json.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from retrieve_textbook import (
    DEFAULT_DB_PATH,
    TextbookRetriever,
    build_query_concepts,
    normalize_kannada_for_search,
)
from verify_gemma3 import (
    GEMMA_MODEL,
    LLAMA_DIR,
    LLAMA_SERVER,
    analyze_scripts,
    read_proc_memory_mb,
    stream_chat_completion,
    wait_for_server,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "retrieval_eval.json"
REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "short_context_experiment.json"
LOG_PATH = PROJECT_ROOT / "data" / "eval" / "llama_server_short_ctx.log"

IN_SCOPE_IDS = ["kn_c6_01", "kn_c6_06", "kn_c7_02", "kn_c7_07", "kn_c8_03"]
OUT_OF_SCOPE_ID = "neg_04"

SYSTEM_PROMPT = (
    "ನೀವು ಕರ್ನಾಟಕ 6-8ನೇ ತರಗತಿ ವಿಜ್ಞಾನ ಶಿಕ್ಷಕರು. "
    "ಕೆಳಗೆ ನೀಡಿರುವ ಪಠ್ಯಪುಸ್ತಕದ ಸಾಲುಗಳನ್ನು ಮಾತ್ರ ಬಳಸಿ ವಿದ್ಯಾರ್ಥಿಯ ಪ್ರಶ್ನೆಗೆ "
    "2-3 ಸರಳ ಮತ್ತು ಸ್ಪಷ್ಟ ಕನ್ನಡ ವಾಕ್ಯಗಳಲ್ಲಿ ಉತ್ತರಿಸಿ. "
    "ಬೇರೆ ಭಾಷೆಯ ಅಕ್ಷರಗಳನ್ನು ಅಥವಾ ಪಠ್ಯದಲ್ಲಿ ಇಲ್ಲದ ಮಾಹಿತಿಯನ್ನು ಸೇರಿಸಬೇಡಿ. "
    "ಉತ್ತರ ಪಠ್ಯದಲ್ಲಿ ಇಲ್ಲದಿದ್ದರೆ 'ಈ ಪಠ್ಯಭಾಗದಲ್ಲಿ ಉತ್ತರ ಲಭ್ಯವಿಲ್ಲ.' ಎಂದು ಮಾತ್ರ ಹೇಳಿ."
)


def has_cyrillic_or_cjk_leak(text: str) -> list[str]:
    """Detect non-Kannada non-ASCII script characters (Cyrillic, CJK, etc.)."""
    leaked: list[str] = []
    for ch in text:
        cp = ord(ch)
        if ch.isspace() or ch.isdigit():
            continue
        if 0x0C80 <= cp <= 0x0CFF:
            continue
        if 0x0020 <= cp <= 0x007E:
            continue
        if cp in (0x200C, 0x200D, 0x2018, 0x2019, 0x201C, 0x201D, 0x2013, 0x2014, 0x0964):
            continue
        leaked.append(ch)
    return sorted(set(leaked))


def full_script_audit(text: str) -> dict[str, object]:
    """Combine Indic script audit with broader unexpected-script checks."""
    base = analyze_scripts(text)
    extra_non_kn = has_cyrillic_or_cjk_leak(text)
    base["unexpected_non_kannada_chars"] = extra_non_kn
    base["has_any_script_leak"] = bool(base["has_non_kannada_indic_leak"] or extra_non_kn)
    return base


def score_segment(
    segment: str,
    concepts: list[list[str]],
    chunk_rank: int,
) -> tuple[float, int]:
    """Score a verbatim paragraph or sentence against query concepts."""
    norm_seg = normalize_kannada_for_search(segment)
    matched_concepts = 0
    total_hits = 0
    for variants in concepts:
        hit = False
        for var in variants:
            if var and var in norm_seg:
                total_hits += norm_seg.count(var)
                hit = True
        if hit:
            matched_concepts += 1

    # Prefer segments covering more distinct query concepts and from higher-ranked chunks
    rank_bonus = max(0.0, 0.3 - 0.1 * chunk_rank)
    score = (matched_concepts * 3.0) + min(total_hits, 5) * 0.4 + rank_bonus
    return score, matched_concepts


def build_paragraph_blocks(text: str, target_words: int = 75) -> list[str]:
    """Group verbatim lines from a chunk into coherent ~50-90 word paragraph blocks."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    blocks: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for ln in lines:
        w = len(ln.split())
        if buf and buf_words + w > target_words:
            blocks.append("\n".join(buf))
            buf = [ln]
            buf_words = w
        else:
            buf.append(ln)
            buf_words += w
    if buf:
        blocks.append("\n".join(buf))
    return blocks


def extract_relevant_paragraphs(
    query: str,
    retrieved_results: list[dict],
    max_words: int = 150,
    max_blocks: int = 2,
) -> tuple[str, list[dict]]:
    """Select the top 1-2 verbatim paragraph blocks from retrieved chunks."""
    concepts = build_query_concepts(query)
    candidates: list[tuple[float, int, int, str, dict]] = []

    for c_idx, chunk in enumerate(retrieved_results[:2]):
        for b_idx, block in enumerate(build_paragraph_blocks(chunk["text"])):
            words = len(block.split())
            if words < 6:
                continue
            sc, matched = score_segment(block, concepts, c_idx)
            if matched > 0:
                candidates.append((sc, c_idx, b_idx, block, chunk))

    if not candidates and retrieved_results:
        first_blocks = build_paragraph_blocks(retrieved_results[0]["text"])
        chosen = [(0, 0, first_blocks[0], retrieved_results[0])] if first_blocks else []
    else:
        candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
        chosen = []
        used_words = 0
        for sc, c_idx, b_idx, block, chunk in candidates:
            w = len(block.split())
            if chosen and (len(chosen) >= max_blocks or used_words + w > max_words):
                continue
            chosen.append((c_idx, b_idx, block, chunk))
            used_words += w

        # Restore natural textbook order
        chosen.sort(key=lambda x: (x[0], x[1]))

    context_text = "\n\n".join(item[2] for item in chosen)
    citations = deduplicate_citations([item[3] for item in chosen])
    return context_text, citations


def split_verbatim_sentences(text: str) -> list[str]:
    """Split chunk text into verbatim sentences while preserving original wording."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sentences: list[str] = []
    for ln in lines:
        parts = re.split(r"(?<=[?!।])\s+|(?<=[^\d\s]\.)\s+", ln)
        for p in parts:
            s = p.strip()
            if s:
                sentences.append(s)
    return sentences


def extract_top_sentences(
    query: str,
    retrieved_results: list[dict],
    min_sentences: int = 2,
    max_sentences: int = 5,
    max_words: int = 100,
) -> tuple[str, list[dict]]:
    """Select the 2-5 most relevant verbatim sentences from retrieved chunks."""
    concepts = build_query_concepts(query)
    candidates: list[tuple[float, int, int, str, dict]] = []

    for c_idx, chunk in enumerate(retrieved_results[:3]):
        sents = split_verbatim_sentences(chunk["text"])
        for s_idx, sent in enumerate(sents):
            words = len(sent.split())
            if words < 4:
                continue
            sc, matched = score_segment(sent, concepts, c_idx)
            # Small preference for complete explanatory sentences over bare labels
            if words >= 7:
                sc += 0.25
            if matched > 0:
                candidates.append((sc, c_idx, s_idx, sent, chunk))

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    chosen: list[tuple[int, int, str, dict]] = []
    seen_texts: set[str] = set()
    used_words = 0

    for sc, c_idx, s_idx, sent, chunk in candidates:
        if sent in seen_texts:
            continue
        w = len(sent.split())
        if len(chosen) >= min_sentences and (len(chosen) >= max_sentences or used_words + w > max_words):
            break
        seen_texts.add(sent)
        chosen.append((c_idx, s_idx, sent, chunk))
        used_words += w

    # Ensure at least min_sentences if available from top chunk
    if len(chosen) < min_sentences and retrieved_results:
        for s_idx, sent in enumerate(split_verbatim_sentences(retrieved_results[0]["text"])):
            if sent not in seen_texts and len(sent.split()) >= 4:
                seen_texts.add(sent)
                chosen.append((0, s_idx, sent, retrieved_results[0]))
            if len(chosen) >= min_sentences:
                break

    chosen.sort(key=lambda x: (x[0], x[1]))
    context_text = "\n".join(item[2] for item in chosen)
    citations = deduplicate_citations([item[3] for item in chosen])
    return context_text, citations


def deduplicate_citations(chunks: list[dict]) -> list[dict]:
    """Build clean deduplicated SQLite citation records."""
    seen: set[str] = set()
    cites: list[dict] = []
    for ch in chunks:
        cid = ch["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)
        cites.append(
            {
                "chunk_id": cid,
                "class": ch["class"],
                "textbook": ch["textbook"],
                "part": ch["part"],
                "chapter": ch["chapter"],
                "page_numbers": ch["page_numbers"],
            }
        )
    return cites


def load_experiment_questions() -> tuple[list[dict], dict]:
    """Load the 5 in-scope Kannada questions and 1 out-of-scope question."""
    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in items}
    in_scope = [by_id[qid] for qid in IN_SCOPE_IDS]
    out_of_scope = by_id[OUT_OF_SCOPE_ID]
    return in_scope, out_of_scope


def build_context_variants(query: str, retrieval_resp: dict) -> dict[str, tuple[str, list[dict]]]:
    """Create the 3 controlled context regimes from retrieved SQLite chunks."""
    results = retrieval_resp["results"]
    full_text = results[0]["text"]
    full_cites = deduplicate_citations([results[0]])

    para_text, para_cites = extract_relevant_paragraphs(query, results, max_words=150, max_blocks=2)
    sent_text, sent_cites = extract_top_sentences(
        query, results, min_sentences=2, max_sentences=5, max_words=100
    )
    return {
        "full_chunk": (full_text, full_cites),
        "relevant_paragraphs": (para_text, para_cites),
        "top_sentences": (sent_text, sent_cites),
    }


def main() -> int:
    """Run controlled short-context comparison and save JSON report."""
    for p in (LLAMA_SERVER, GEMMA_MODEL, DEFAULT_DB_PATH, EVAL_PATH):
        if not p.exists():
            print(f"Error: required path missing: {p}", file=sys.stderr)
            return 1

    in_scope_qs, out_of_scope_q = load_experiment_questions()

    port = 8091
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    cmd = [
        str(LLAMA_SERVER),
        "-m",
        str(GEMMA_MODEL),
        "-c",
        "2048",
        "-np",
        "1",
        "-t",
        "2",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
    ]

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_file = LOG_PATH.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)

    try:
        load_sec = wait_for_server(base_url, proc, timeout_sec=90.0)
        ram_after_load = read_proc_memory_mb(proc.pid)

        question_runs: list[dict] = []
        regime_names = ("full_chunk", "relevant_paragraphs", "top_sentences")
        regime_metrics: dict[str, list[dict]] = {r: [] for r in regime_names}

        with TextbookRetriever(db_path=DEFAULT_DB_PATH) as retriever:
            # 1. Test all 5 in-scope questions across all 3 context regimes
            for q in in_scope_qs:
                ret = retriever.search(
                    query=q["query"],
                    top_k=3,
                    class_filter=q.get("class_filter"),
                )
                if not ret["found"] or not ret["results"]:
                    raise RuntimeError(f"Retriever failed on in-scope question {q['id']}")

                variants = build_context_variants(q["query"], ret)
                q_entry = {
                    "id": q["id"],
                    "query": q["query"],
                    "expected_chapter": q["expected_chapter"],
                    "expected_pages": q["expected_pages"],
                    "retrieval_latency_ms": ret["latency_ms"],
                    "retrieval_top_score": ret["top_score"],
                    "regimes": {},
                }

                for regime in regime_names:
                    ctx_text, citations = variants[regime]
                    user_msg = (
                        f"ಪಠ್ಯಪುಸ್ತಕದ ಭಾಗ:\n{ctx_text}\n\n"
                        f"ವಿದ್ಯಾರ್ಥಿಯ ಪ್ರಶ್ನೆ: {q['query']}\n"
                        "ಸರಳ ಕನ್ನಡ ಉತ್ತರ:"
                    )
                    print(
                        f"Running {q['id']} [{regime}] "
                        f"(ctx_words={len(ctx_text.split())})...",
                        flush=True,
                    )
                    gen = stream_chat_completion(
                        base_url,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                        ],
                        max_tokens=180,
                        temperature=0.1,
                    )
                    audit = full_script_audit(str(gen["response"]))
                    gen["script_analysis"] = audit

                    run_record = {
                        "context_words": len(ctx_text.split()),
                        "context_chars": len(ctx_text),
                        "context_preview": ctx_text[:300],
                        "context_text": ctx_text,
                        "citations": citations,
                        **gen,
                    }
                    q_entry["regimes"][regime] = run_record
                    regime_metrics[regime].append(run_record)
                    print(
                        f"  -> prompt_tok={gen['prompt_tokens']}, ttft={gen['ttft_sec']}s, "
                        f"total={gen['total_sec']}s, leak={audit['has_any_script_leak']}",
                        flush=True,
                    )

                question_runs.append(q_entry)

            # 2. Test out-of-scope question via retriever abstention gate
            oos_ret = retriever.search(
                query=out_of_scope_q["query"],
                top_k=3,
                class_filter=out_of_scope_q.get("class_filter"),
            )
            out_of_scope_result = {
                "id": out_of_scope_q["id"],
                "query": out_of_scope_q["query"],
                "retrieval_found": oos_ret["found"],
                "retrieval_top_score": oos_ret["top_score"],
                "retrieval_latency_ms": oos_ret["latency_ms"],
                "llm_called": False,
                "response": oos_ret.get("message_kn") or oos_ret.get("abstention_reason"),
                "citations": [],
            }

            # 3. Also verify LLM-level abstention on short sentence context for an unrelated question
            unrelated_q = "ಗುರುತ್ವಾಕರ್ಷಣ ಬಲವನ್ನು ಕಂಡುಹಿಡಿದ ವಿಜ್ಞಾನಿ ಯಾರು?"
            sample_ctx, sample_cites = build_context_variants(
                in_scope_qs[3]["query"],
                retriever.search(query=in_scope_qs[3]["query"], top_k=3, class_filter="class7"),
            )["top_sentences"]
            llm_oos_gen = stream_chat_completion(
                base_url,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"ಪಠ್ಯಪುಸ್ತಕದ ಭಾಗ:\n{sample_ctx}\n\n"
                            f"ವಿದ್ಯಾರ್ಥಿಯ ಪ್ರಶ್ನೆ: {unrelated_q}\n"
                            "ಸರಳ ಕನ್ನಡ ಉತ್ತರ:"
                        ),
                    },
                ],
                max_tokens=100,
                temperature=0.1,
            )
            llm_oos_gen["script_analysis"] = full_script_audit(str(llm_oos_gen["response"]))
            llm_abstention_check = {
                "query": unrelated_q,
                "context_words": len(sample_ctx.split()),
                "citations": sample_cites,
                **llm_oos_gen,
            }

        ram_after_experiment = read_proc_memory_mb(proc.pid)

        summary_by_regime: dict[str, dict] = {}
        for regime, items in regime_metrics.items():
            n = len(items)
            summary_by_regime[regime] = {
                "count": n,
                "avg_context_words": round(sum(x["context_words"] for x in items) / n, 1),
                "avg_prompt_tokens": round(sum(x["prompt_tokens"] for x in items) / n, 1),
                "avg_generated_tokens": round(sum(x["generated_tokens"] for x in items) / n, 1),
                "avg_ttft_sec": round(sum(x["ttft_sec"] for x in items) / n, 2),
                "avg_total_sec": round(sum(x["total_sec"] for x in items) / n, 2),
                "avg_gen_tok_per_sec": round(sum(x["generation_tok_per_sec"] for x in items) / n, 2),
                "script_leak_count": sum(
                    1 for x in items if x["script_analysis"]["has_any_script_leak"]
                ),
            }

        report = {
            "model_path": str(GEMMA_MODEL),
            "threads": 2,
            "context_size": 2048,
            "model_load_sec": load_sec,
            "ram_after_load_mb": ram_after_load,
            "ram_after_experiment_mb": ram_after_experiment,
            "summary_by_regime": summary_by_regime,
            "out_of_scope_retrieval_abstention": out_of_scope_result,
            "in_context_llm_abstention_check": llm_abstention_check,
            "question_runs": question_runs,
        }
        REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved experiment report to {REPORT_PATH}", flush=True)
        print(json.dumps(summary_by_regime, indent=2, ensure_ascii=False), flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()


if __name__ == "__main__":
    sys.exit(main())
