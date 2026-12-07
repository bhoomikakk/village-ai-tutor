#!/usr/bin/env python3
"""Isolated Phase 4.2A experiment: context extraction strategies A/B/C + SWA diagnostics.

Does not modify Stage 1-3 scripts, database, evaluation files, or ../llama2.c.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from retrieve_textbook import (  # noqa: E402
    TextbookRetriever,
    build_query_concepts,
    normalize_kannada_for_search,
)

LLAMA_DIR = PROJECT_ROOT / "tools" / "llama.cpp" / "llama-b13024"
LLAMA_SERVER = LLAMA_DIR / "llama-server"
GEMMA_MODEL = PROJECT_ROOT / "models" / "gemma-3-1b-it-Q4_K_M.gguf"
REPORT_PATH = EXPERIMENT_DIR / "phase4_2a_report.json"
LOG_PATH = EXPERIMENT_DIR / "llama_server_phase4_2a.log"

TEST_QUESTIONS = [
    "ತಾಯಿಬೇರು ಮತ್ತು ತಂತುಬೇರು ವ್ಯವಸ್ಥೆಯ ನಡುವಿನ ವ್ಯತ್ಯಾಸವೇನು?",
    "ನೀರಿನ ಆವಿಯಾಗುವಿಕೆ ಮತ್ತು ಮಳೆ ಹೇಗೆ ಉಂಟಾಗುತ್ತದೆ?",
    "ಸಸ್ಯಗಳಲ್ಲಿ ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಮತ್ತು ಕ್ಲೋರೋಫಿಲ್‌ ಪಾತ್ರ ಏನು?",
    "ಒತ್ತಡದ ಏಕಮಾನ ಪ್ಯಾಸ್ಕಲ್‌ ಮತ್ತು ನ್ಯೂಟನ್‌ ಎಂದರೇನು?",
    "ಎಲೆಗಳು ಆಹಾರ ತಯಾರಿಸಲು ಏನೇನು ಬಳಸುತ್ತವೆ?",
]
OUT_OF_SCOPE_QUESTION = "ಬಿರಿಯಾನಿ ಮಾಡುವ ವಿಧಾನವನ್ನು ಕನ್ನಡದಲ್ಲಿ ತಿಳಿಸಿ"

EXPLANATORY_CUES = [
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
    "ಮುಖ್ಯ ಬೇರ",
    "ಗೊಂಚಲಾಗಿ",
    "ಕವಲೊಡೆದು",
    "ರೂಪದಲ್ಲಿ ಭೂಮಿಗೆ",
    "ಮೋಡಗಳಾಗ",
    "ಸಾಂದ್ರೀಕರಣಗೊಂಡು",
]


def is_prose_line(line: str) -> bool:
    """Return True if a verbatim OCR line looks like readable Kannada prose."""
    s = line.strip()
    if not s or len(s.split()) < 4:
        return False
    kannada_chars = sum(1 for c in s if 0x0C80 <= ord(c) <= 0x0CFF)
    non_space = sum(1 for c in s if not c.isspace())
    if non_space == 0 or kannada_chars / non_space < 0.60:
        return False
    if re.match(r"^(ಚಿತ್ರ|ಕೋಷ್ಟಕ|ಟೋ)\b", s):
        return False
    if re.match(r"^[\(\[]?[0-9a-zA-Z೦-೯]+[\)\].:]", s) and (
        len(s.split()) < 8 or s.count("(") >= 2
    ):
        return False
    if s.count("(") >= 2 and s.count("/") >= 1:
        return False
    return True


def concept_hits(norm_text: str, concepts: list[list[str]]) -> tuple[int, float]:
    """Count exact concept hits plus conservative 4-char root/suffix hits."""
    matched = 0
    partial = 0.0
    for variants in concepts:
        if any(v in norm_text for v in variants):
            matched += 1
        else:
            for v in variants:
                if len(v) >= 5 and any(0x0C80 <= ord(c) <= 0x0CFF for c in v):
                    if v[:4] in norm_text or v[-4:] in norm_text:
                        partial += 0.6
                        break
    return matched, partial


def score_line(line: str, concepts: list[list[str]]) -> float:
    """Score a verbatim textbook line for relevance and explanatory density."""
    if not is_prose_line(line):
        return -10.0
    norm = normalize_kannada_for_search(line)
    matched, partial = concept_hits(norm, concepts)
    cue_hits = sum(1 for cue in EXPLANATORY_CUES if cue in norm)
    score = matched * 3.0 + partial * 1.5
    if matched > 0 or partial > 0:
        score += cue_hits * 1.4
    else:
        score += cue_hits * 0.4
    if line.strip().endswith(("?", ")")):
        score -= 2.5
    if any(
        w in line
        for w in ("ಚಟುವಟಿಕೆ", "ಕೋಷ್ಟಕ", "ಚಿತ್ರ", "ದಾಖಲಿಸಿ", "ಸಂಗ್ರಹಿಸಿ", "ತೆಗೆದುಕೊಂಡು", "ತೆಗೆದುಕೊ೦ಡನು")
    ):
        score -= 2.0
    if re.search(r"\d+\.\d+\s*:", line):
        score -= 3.0
    return score


def extract_paragraphs_b(text: str, concepts: list[list[str]], max_paras: int = 2) -> str:
    """Strategy B: extract 1-2 relevant verbatim paragraphs from the retrieved chunk."""
    lines = text.splitlines()
    blocks: list[list[int]] = []
    cur: list[int] = []
    non_prose_streak = 0
    for idx, ln in enumerate(lines):
        s = ln.strip()
        is_break = (
            s.startswith(("ಚಟುವಟಿಕೆ", "ಕೋಷ್ಟಕ", "ರೋಚಕ ಸಂಗತಿಗಳು", "ನಾವೀಗ ಮುಕ್ತಾಯಗೊಳಿಸೋಣ"))
            or bool(re.match(r"^\d+\.\d+", s))
        )
        if is_break and cur:
            blocks.append(cur)
            cur = []
            non_prose_streak = 0
        if is_prose_line(ln):
            cur.append(idx)
            non_prose_streak = 0
            if len(cur) >= 10:
                blocks.append(cur)
                cur = []
        else:
            non_prose_streak += 1
            if non_prose_streak >= 3 and cur:
                blocks.append(cur)
                cur = []
    if cur:
        blocks.append(cur)

    scored_blocks: list[tuple[float, int, list[int]]] = []
    for b_idx, line_indices in enumerate(blocks):
        block_text = "\n".join(lines[i] for i in line_indices)
        norm = normalize_kannada_for_search(block_text)
        matched, partial = concept_hits(norm, concepts)
        line_scores = sum(max(0.0, score_line(lines[i], concepts)) for i in line_indices)
        total_score = matched * 4.5 + partial * 2.0 + line_scores
        scored_blocks.append((total_score, b_idx, line_indices))

    scored_blocks.sort(key=lambda x: x[0], reverse=True)
    chosen = sorted(scored_blocks[:max_paras], key=lambda x: x[1])
    out_lines: list[str] = []
    for _, _, idxs in chosen:
        out_lines.extend(lines[i] for i in idxs)
    return "\n".join(out_lines)


def extract_sentences_c(text: str, concepts: list[list[str]], max_sents: int = 5) -> str:
    """Strategy C: extract 2-5 most relevant verbatim sentences from the chunk."""
    lines = text.splitlines()
    scored: list[tuple[float, int, str]] = []
    for idx, ln in enumerate(lines):
        sc = score_line(ln, concepts)
        if sc > 0.5:
            scored.append((sc, idx, ln))
    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = sorted(scored[:max_sents], key=lambda x: x[1])
    if len(chosen) < 2:
        fallback = [(score_line(ln, concepts), i, ln) for i, ln in enumerate(lines) if is_prose_line(ln)]
        fallback.sort(key=lambda x: x[0], reverse=True)
        chosen = sorted(fallback[:2], key=lambda x: x[1])
    return "\n".join(ln for _, _, ln in chosen)


def analyze_scripts(text: str) -> dict[str, object]:
    """Detect Kannada purity vs Telugu, Tamil, Bengali, Devanagari, Cyrillic, Latin leakage."""
    counts = {
        "kannada": 0,
        "telugu": 0,
        "tamil": 0,
        "bengali": 0,
        "devanagari": 0,
        "malayalam": 0,
        "cyrillic": 0,
        "latin_alpha": 0,
        "digits": 0,
        "other_non_space": 0,
    }
    leaked_chars: list[str] = []
    for ch in text:
        cp = ord(ch)
        if ch.isspace():
            continue
        if 0x0C80 <= cp <= 0x0CFF:
            counts["kannada"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["telugu"] += 1
            leaked_chars.append(ch)
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["tamil"] += 1
            leaked_chars.append(ch)
        elif 0x0980 <= cp <= 0x09FF:
            counts["bengali"] += 1
            leaked_chars.append(ch)
        elif 0x0900 <= cp <= 0x097F:
            counts["devanagari"] += 1
            leaked_chars.append(ch)
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["malayalam"] += 1
            leaked_chars.append(ch)
        elif 0x0400 <= cp <= 0x04FF:
            counts["cyrillic"] += 1
            leaked_chars.append(ch)
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            counts["latin_alpha"] += 1
        elif ch.isdigit():
            counts["digits"] += 1
        else:
            counts["other_non_space"] += 1

    has_foreign_script = any(
        counts[k] > 0 for k in ("telugu", "tamil", "bengali", "devanagari", "malayalam", "cyrillic")
    )
    return {
        "char_counts": counts,
        "has_foreign_script_leak": has_foreign_script,
        "leaked_chars": sorted(set(leaked_chars)),
    }


def read_proc_memory_mb(pid: int) -> dict[str, float]:
    """Read VmRSS and VmHWM in MiB from /proc/<pid>/status."""
    stats: dict[str, float] = {}
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return stats
    for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, val = line.split(":", 1)
            stats[key] = round(int(val.strip().split()[0]) / 1024.0, 2)
    return stats


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout_sec: float = 90.0) -> float:
    """Wait until llama-server /health returns status ok."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200 and json.loads(resp.read().decode("utf-8")).get("status") == "ok":
                    return round(time.monotonic() - t0, 3)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            pass
        time.sleep(0.25)
    raise TimeoutError("Timed out waiting for llama-server /health")


def stream_chat_completion(
    base_url: str,
    messages: list[dict[str, str]],
    max_tokens: int = 160,
    temperature: float = 0.1,
) -> dict[str, object]:
    """Stream /v1/chat/completions and return response, timing, and script stats."""
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
        "repeat_penalty": 1.1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.monotonic()
    ttft_sec: float | None = None
    chunks_text: list[str] = []
    timings: dict = {}
    usage: dict = {}
    finish_reason: str | None = None

    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            if "timings" in event:
                timings = event["timings"]
            if "usage" in event and event["usage"]:
                usage = event["usage"]
            choices = event.get("choices") or []
            if choices:
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    if ttft_sec is None:
                        ttft_sec = round(time.monotonic() - t_start, 3)
                    chunks_text.append(content)

    total_sec = round(time.monotonic() - t_start, 3)
    full_text = "".join(chunks_text).strip()
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    gen_tps = (
        round(timings["predicted_per_second"], 2)
        if "predicted_per_second" in timings
        else (round(pred_n / (pred_ms / 1000.0), 2) if pred_ms > 0 else 0.0)
    )
    prompt_tps = (
        round(timings["prompt_per_second"], 2)
        if "prompt_per_second" in timings
        else (round(prompt_n / (prompt_ms / 1000.0), 2) if prompt_ms > 0 else 0.0)
    )
    return {
        "response": full_text,
        "finish_reason": finish_reason,
        "ttft_sec": ttft_sec if ttft_sec is not None else total_sec,
        "total_sec": total_sec,
        "prompt_tokens": prompt_n,
        "generated_tokens": pred_n,
        "prompt_tok_per_sec": prompt_tps,
        "generation_tok_per_sec": gen_tps,
        "script_analysis": analyze_scripts(full_text),
    }


def build_tutor_messages(context_text: str, citation: dict, question: str) -> list[dict[str, str]]:
    """Build grounded Kannada tutor prompt preserving SQLite metadata."""
    system_prompt = (
        "ನೀವು 6-8ನೇ ತರಗತಿ ವಿಜ್ಞಾನ ಶಿಕ್ಷಕರು. "
        "ಕೆಳಗೆ ನೀಡಿರುವ ಪಠ್ಯಪುಸ್ತಕ ಭಾಗದ ಮಾಹಿತಿಯನ್ನು ಮಾತ್ರ ಬಳಸಿ ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಚಿಕ್ಕದಾಗಿ (2-4 ವಾಕ್ಯಗಳಲ್ಲಿ) ಉತ್ತರಿಸಿ. "
        "ಬೇರೆ ಭಾಷೆಯ ಲಿಪಿಯನ್ನು (ತೆಲುಗು, ತಮಿಳು, ಹಿಂದಿ, ಬಂಗಾಳಿ, ಇತ್ಯಾದಿ) ಬಳಸಬೇಡಿ. "
        "ಪಠ್ಯಭಾಗದಲ್ಲಿ ಉತ್ತರ ಸ್ಪಷ್ಟವಾಗಿ ಇಲ್ಲದಿದ್ದರೆ, 'ಈ ಪಠ್ಯಭಾಗದಲ್ಲಿ ಉತ್ತರ ಲಭ್ಯವಿಲ್ಲ.' ಎಂದು ಮಾತ್ರ ಉತ್ತರಿಸಿ; "
        "ಸ್ವಂತವಾಗಿ ಊಹಿಸಬೇಡಿ ಮತ್ತು ಹೊಸ ಉಲ್ಲೇಖ/ಪುಟ ಸಂಖ್ಯೆಗಳನ್ನು ಸೇರಿಸಬೇಡಿ."
    )
    user_prompt = (
        f"ಮೂಲ (SQLite ದಾಖಲೆ): {citation['textbook']} | {citation['chapter']} | ಪುಟಗಳು: {citation['page_numbers']}\n\n"
        f"ಪಠ್ಯಪುಸ್ತಕ ಭಾಗ:\n{context_text}\n\n"
        f"ಪ್ರಶ್ನೆ: {question}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def main() -> int:
    """Run Phase 4.2A context strategy comparison and SWA diagnostics."""
    port = 8091
    base_url = f"http://127.0.0.1:{port}"
    ctx_size = 2048

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    cmd = [
        str(LLAMA_SERVER),
        "-m",
        str(GEMMA_MODEL),
        "-c",
        str(ctx_size),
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
    log_file = LOG_PATH.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)

    try:
        load_sec = wait_for_server(base_url, proc, timeout_sec=90.0)
        ram_after_load = read_proc_memory_mb(proc.pid)
        peak_ram_seen = dict(ram_after_load)

        def update_peak() -> dict[str, float]:
            cur = read_proc_memory_mb(proc.pid)
            for k, v in cur.items():
                peak_ram_seen[k] = max(peak_ram_seen.get(k, 0.0), v)
            return cur

        question_results = []
        with TextbookRetriever() as retriever:
            for q in TEST_QUESTIONS:
                ret = retriever.search(q, top_k=3)
                top = ret["results"][0]
                citation = {
                    "chunk_id": top["chunk_id"],
                    "class": top["class"],
                    "textbook": top["textbook"],
                    "chapter": top["chapter"],
                    "page_numbers": top["page_numbers"],
                    "retrieval_score": top["score"],
                }
                concepts = build_query_concepts(q)
                ctx_a = top["text"]
                ctx_b = extract_paragraphs_b(top["text"], concepts, max_paras=2)
                ctx_c = extract_sentences_c(top["text"], concepts, max_sents=5)

                strategies_out = {}
                for label, ctx in (("A_full_chunk", ctx_a), ("B_1_2_paragraphs", ctx_b), ("C_2_5_sentences", ctx_c)):
                    msgs = build_tutor_messages(ctx, citation, q)
                    res = stream_chat_completion(base_url, msgs, max_tokens=160, temperature=0.1)
                    ram_now = update_peak()
                    strategies_out[label] = {
                        "context_words": len(ctx.split()),
                        "context_chars": len(ctx),
                        "context_preview": ctx[:220],
                        "context_text": ctx,
                        "ram_mb": ram_now,
                        **res,
                    }

                question_results.append(
                    {
                        "question": q,
                        "citation": citation,
                        "strategies": strategies_out,
                    }
                )

            # Out-of-scope test: check both retriever abstention AND LLM refusal when given a chunk
            oos_ret = retriever.search(OUT_OF_SCOPE_QUESTION, top_k=3)
            # Supply a real textbook chunk (e.g. roots chunk) to test LLM refusal across A/B/C
            ref_chunk = retriever.search(TEST_QUESTIONS[0], top_k=1)["results"][0]
            ref_cit = {
                "chunk_id": ref_chunk["chunk_id"],
                "class": ref_chunk["class"],
                "textbook": ref_chunk["textbook"],
                "chapter": ref_chunk["chapter"],
                "page_numbers": ref_chunk["page_numbers"],
            }
            ref_concepts = build_query_concepts(TEST_QUESTIONS[0])
            oos_llm = {}
            for label, ctx in (
                ("A_full_chunk", ref_chunk["text"]),
                ("B_1_2_paragraphs", extract_paragraphs_b(ref_chunk["text"], ref_concepts, max_paras=2)),
                ("C_2_5_sentences", extract_sentences_c(ref_chunk["text"], ref_concepts, max_sents=5)),
            ):
                msgs = build_tutor_messages(ctx, ref_cit, OUT_OF_SCOPE_QUESTION)
                res = stream_chat_completion(base_url, msgs, max_tokens=100, temperature=0.1)
                update_peak()
                oos_llm[label] = res

        # SWA 512-token empirical diagnostics
        clean_photo = (
            "ಹಸಿರು ಎಲೆಗಳಲ್ಲಿ ಕ್ಲೋರೋಫಿಲ್‌ ಎಂಬ ಹಸಿರು ವರ್ಣದ್ರವ್ಯವಿದೆ. "
            "ಸೂರ್ಯನ ಬೆಳಕಿನ ಉಪಸ್ಥಿತಿಯಲ್ಲಿ ಎಲೆಗಳು ನೀರು ಮತ್ತು ಕಾರ್ಬನ್‌ ಡೈಆಕ್ಸೈಡ್‌ ಬಳಸಿ "
            "ಆಹಾರ (ಪಿಷ್ಟ) ತಯಾರಿಸುತ್ತವೆ. ಈ ಪ್ರಕ್ರಿಯೆಯನ್ನು ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಎನ್ನುತ್ತಾರೆ."
        )
        clean_filler_block = (
            "ನಮ್ಮ ಸುತ್ತಮುತ್ತಲಿನ ಜಗತ್ತಿನಲ್ಲಿ ಹಲವು ವಿಧದ ಸಸ್ಯಗಳು ಮತ್ತು ಪ್ರಾಣಿಗಳು ವಾಸಿಸುತ್ತವೆ. "
            "ಕೆಲವು ಸಸ್ಯಗಳು ಎತ್ತರವಾಗಿದ್ದು ಗಟ್ಟಿ ಕಾಂಡವನ್ನು ಹೊಂದಿರುತ್ತವೆ, ಅವುಗಳನ್ನು ಮರಗಳು ಎನ್ನುತ್ತಾರೆ. "
            "ಸಣ್ಣ ಗಾತ್ರದ ಸಸ್ಯಗಳನ್ನು ಮೂಲಿಕೆಗಳು ಮತ್ತು ಪೊದೆಗಳು ಎಂದು ವರ್ಗೀಕರಿಸಲಾಗುತ್ತದೆ. "
            "ವಿಜ್ಞಾನದಲ್ಲಿ ವಸ್ತುಗಳನ್ನು ಅವುಗಳ ಗುಣಲಕ್ಷಣಗಳ ಆಧಾರದ ಮೇಲೆ ಗುಂಪು ಮಾಡುವುದು ಬಹಳ ಉಪಯುಕ್ತವಾಗಿದೆ. "
            "ನೀರು ಘನ, ದ್ರವ ಮತ್ತು ಅನಿಲ ಎಂಬ ಮೂರು ಸ್ಥಿತಿಗಳಲ್ಲಿ ಕಂಡುಬರುತ್ತದೆ. "
            "ಲೋಹಗಳು ಉಷ್ಣ ಮತ್ತು ವಿದ್ಯುತ್‌ನ ಉತ್ತಮ ವಾಹಕಗಳಾಗಿವೆ, ಆದರೆ ಮರ ಮತ್ತು ಪ್ಲಾಸ್ಟಿಕ್‌ ದುರ್ಬಲ ವಾಹಕಗಳಾಗಿವೆ."
        )
        clean_long_filler = "\n".join([clean_filler_block] * 4)
        noisy_ocr_short = "\n".join(ref_chunk["text"].splitlines()[:12])

        diag_cit = {
            "textbook": "7th Kannada Science Part - 2",
            "chapter": "ಅಧ್ಯಾಯ 10: ಸಸ್ಯಗಳಲ್ಲಿ ಜೀವ ಕ್ರಿಯೆಗಳು",
            "page_numbers": [74, 75],
        }
        q_photo = "ಎಲೆಗಳು ಆಹಾರ ತಯಾರಿಸಲು ಏನೇನು ಬಳಸುತ್ತವೆ?"
        swa_diagnostics = {}
        for d_name, d_ctx, d_q in [
            ("diag_1_clean_under_512", clean_photo, q_photo),
            ("diag_2_clean_over_512_answer_late", clean_long_filler + "\n" + clean_photo, q_photo),
            ("diag_3_clean_over_512_answer_early", clean_photo + "\n" + clean_long_filler, q_photo),
            ("diag_4_noisy_ocr_under_512", noisy_ocr_short, TEST_QUESTIONS[0]),
        ]:
            msgs = build_tutor_messages(d_ctx, diag_cit, d_q)
            res = stream_chat_completion(base_url, msgs, max_tokens=140, temperature=0.1)
            update_peak()
            swa_diagnostics[d_name] = res

        report = {
            "experiment": "Phase 4.2A - Context Strategy & SWA Diagnostics",
            "model_path": str(GEMMA_MODEL),
            "context_size": ctx_size,
            "threads": 2,
            "model_load_sec": load_sec,
            "ram_after_load_mb": ram_after_load,
            "peak_ram_mb": peak_ram_seen,
            "question_comparisons": question_results,
            "out_of_scope_test": {
                "question": OUT_OF_SCOPE_QUESTION,
                "retriever_result": oos_ret,
                "llm_refusal_with_supplied_context": oos_llm,
            },
            "swa_512_diagnostics": swa_diagnostics,
        }
        REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved Phase 4.2A report to {REPORT_PATH}")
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
