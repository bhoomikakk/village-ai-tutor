#!/usr/bin/env python3
"""Verify standalone llama.cpp + Gemma 3 1B IT Q4_K_M on Kannada science prompts.

Measures:
1. GGUF metadata & chat template inspection
2. Exact token counts (Gemma 3 vs Qwen2.5) on 5 Kannada questions and 3 OCR chunks
3. Model load time, RAM usage (VmRSS / VmHWM), TTFT, prompt & generation speed
4. Grounded Kannada science QA quality, script purity, and abstention behavior

Saves JSON verification report to data/eval/llm_verify_gemma3_1b.json.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LLAMA_DIR = PROJECT_ROOT / "tools" / "llama.cpp" / "llama-b13024"
LLAMA_SERVER = LLAMA_DIR / "llama-server"
LLAMA_TOKENIZE = LLAMA_DIR / "llama-tokenize"
GEMMA_MODEL = PROJECT_ROOT / "models" / "gemma-3-1b-it-Q4_K_M.gguf"
QWEN_MODEL = PROJECT_ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "llm_verify_gemma3_1b.json"
LOG_PATH = PROJECT_ROOT / "data" / "eval" / "llama_server_gemma3_verify.log"

EVAL_QUESTION_IDS = ["kn_c6_01", "kn_c6_06", "kn_c7_02", "kn_c7_07", "kn_c8_03"]
CHUNK_TARGETS = [
    ("6th_kannada_science_part_1_chunks.jsonl", "class6_part1_ch02_004"),
    ("7th_kannada_science_part_2_chunks.jsonl", "class7_part2_ch10_003"),
    ("8th_kannada_science_part_1_chunks.jsonl", "class8_part1_ch06_002"),
]


def read_gguf_metadata(model_path: Path) -> dict[str, object]:
    """Read key GGUF header metadata fields without loading weights."""
    wanted_keys = {
        "general.architecture",
        "general.name",
        "general.quantization_version",
        "gemma3.context_length",
        "gemma3.embedding_length",
        "gemma3.block_count",
        "gemma3.attention.head_count",
        "gemma3.attention.head_count_kv",
        "gemma3.attention.key_length",
        "gemma3.attention.sliding_window",
        "tokenizer.ggml.model",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.tokens",
        "tokenizer.chat_template",
    }
    scalar_fmt = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }

    meta: dict[str, object] = {}
    with model_path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {model_path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        meta["gguf_version"] = ver
        meta["tensor_count"] = n_tensors
        meta["kv_count"] = n_kv

        def read_str() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8", errors="replace")

        def read_val(val_type: int) -> object:
            if val_type in scalar_fmt:
                fmt, size = scalar_fmt[val_type]
                return struct.unpack(fmt, f.read(size))[0]
            if val_type == 8:
                return read_str()
            if val_type == 9:
                elem_type, count = struct.unpack("<IQ", f.read(12))
                if elem_type == 8:
                    for _ in range(count):
                        ln = struct.unpack("<Q", f.read(8))[0]
                        f.seek(ln, 1)
                    return f"<str_array len={count}>"
                if elem_type in scalar_fmt:
                    _, size = scalar_fmt[elem_type]
                    f.seek(count * size, 1)
                    return f"<array type={elem_type} len={count}>"
                raise ValueError(f"Unsupported GGUF array element type {elem_type}")
            raise ValueError(f"Unsupported GGUF value type {val_type}")

        for _ in range(n_kv):
            key = read_str()
            val_type = struct.unpack("<I", f.read(4))[0]
            val = read_val(val_type)
            if key in wanted_keys:
                meta[key] = val

    return meta


def count_tokens(model_path: Path, text: str, no_bos: bool = True) -> dict[str, object]:
    """Tokenize text via llama-tokenize and return count + sample breakdown."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    cmd = [str(LLAMA_TOKENIZE), "-m", str(model_path), "--stdin", "--ids"]
    if no_bos:
        cmd.append("--no-bos")
    proc = subprocess.run(
        cmd,
        input=text.encode("utf-8"),
        capture_output=True,
        env=env,
        check=True,
    )
    out_lines = proc.stdout.decode("utf-8", errors="replace").strip().splitlines()
    ids = json.loads(out_lines[-1])
    return {"token_count": len(ids), "sample_ids": ids[:12]}


def analyze_scripts(text: str) -> dict[str, object]:
    """Count characters by script to detect Telugu/Hindi/English leakage."""
    counts = {
        "kannada": 0,
        "telugu": 0,
        "devanagari": 0,
        "tamil": 0,
        "malayalam": 0,
        "latin_alpha": 0,
        "digits": 0,
        "other_non_space": 0,
    }
    leaked_non_kannada_indic: list[str] = []
    for ch in text:
        cp = ord(ch)
        if ch.isspace():
            continue
        if 0x0C80 <= cp <= 0x0CFF:
            counts["kannada"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["telugu"] += 1
            leaked_non_kannada_indic.append(ch)
        elif 0x0900 <= cp <= 0x097F:
            counts["devanagari"] += 1
            leaked_non_kannada_indic.append(ch)
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["tamil"] += 1
            leaked_non_kannada_indic.append(ch)
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["malayalam"] += 1
            leaked_non_kannada_indic.append(ch)
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            counts["latin_alpha"] += 1
        elif ch.isdigit():
            counts["digits"] += 1
        else:
            counts["other_non_space"] += 1

    return {
        "char_counts": counts,
        "has_non_kannada_indic_leak": bool(leaked_non_kannada_indic),
        "leaked_chars": sorted(set(leaked_non_kannada_indic)),
    }


def read_proc_memory_mb(pid: int) -> dict[str, float]:
    """Read current RSS and peak HWM memory in MiB for a Linux PID."""
    stats: dict[str, float] = {}
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return stats
    for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, val = line.split(":", 1)
            kb = int(val.strip().split()[0])
            stats[key] = round(kb / 1024.0, 2)
    return stats


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout_sec: float = 90.0) -> float:
    """Poll /health until llama-server finishes loading the model."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return round(time.monotonic() - t0, 3)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            pass
        time.sleep(0.25)
    raise TimeoutError("Timed out waiting for llama-server /health")


def stream_chat_completion(
    base_url: str,
    messages: list[dict[str, str]],
    max_tokens: int = 256,
    temperature: float = 0.1,
) -> dict[str, object]:
    """Send a streaming chat completion request and capture TTFT, speed, and text."""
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
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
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

    gen_tok_per_sec = (
        round(timings["predicted_per_second"], 2)
        if "predicted_per_second" in timings
        else (round(pred_n / (pred_ms / 1000.0), 2) if pred_ms > 0 else 0.0)
    )
    prompt_tok_per_sec = (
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
        "prompt_tok_per_sec": prompt_tok_per_sec,
        "generation_tok_per_sec": gen_tok_per_sec,
        "script_analysis": analyze_scripts(full_text),
    }


def load_questions_and_chunks() -> tuple[list[dict], list[dict]]:
    """Load the 5 Kannada questions and 3 textbook chunks used in the comparison."""
    eval_items = json.loads(
        (PROJECT_ROOT / "data" / "eval" / "retrieval_eval.json").read_text(encoding="utf-8")
    )
    by_id = {x["id"]: x for x in eval_items}
    questions = [by_id[qid] for qid in EVAL_QUESTION_IDS]

    chunks: list[dict] = []
    for fname, cid in CHUNK_TARGETS:
        path = PROJECT_ROOT / "data" / "processed" / fname
        for line in path.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            if obj["chunk_id"] == cid:
                chunks.append(obj)
                break
    if len(chunks) != len(CHUNK_TARGETS):
        raise RuntimeError("Failed to find all target chunks in data/processed/")
    return questions, chunks


def main() -> int:
    """Run Gemma 3 1B IT GGUF Q4_K_M tokenizer + grounded QA verification."""
    for req_path in (LLAMA_SERVER, LLAMA_TOKENIZE, GEMMA_MODEL, QWEN_MODEL):
        if not req_path.exists():
            print(f"Error: required file not found: {req_path}", file=sys.stderr)
            return 1

    gguf_meta = read_gguf_metadata(GEMMA_MODEL)
    questions, chunks = load_questions_and_chunks()

    question_tokens = []
    for q in questions:
        text = q["query"]
        words = len(text.split())
        g_tok = count_tokens(GEMMA_MODEL, text, no_bos=True)
        q_tok = count_tokens(QWEN_MODEL, text, no_bos=True)
        question_tokens.append(
            {
                "id": q["id"],
                "query": text,
                "words": words,
                "chars": len(text),
                "utf8_bytes": len(text.encode("utf-8")),
                "gemma3_tokens": g_tok["token_count"],
                "gemma3_tok_per_word": round(g_tok["token_count"] / words, 2),
                "qwen25_tokens": q_tok["token_count"],
                "qwen25_tok_per_word": round(q_tok["token_count"] / words, 2),
                "ratio_qwen_over_gemma": round(q_tok["token_count"] / g_tok["token_count"], 2),
            }
        )

    chunk_tokens = []
    for ch in chunks:
        text = ch["text"]
        words = len(text.split())
        g_tok = count_tokens(GEMMA_MODEL, text, no_bos=True)
        q_tok = count_tokens(QWEN_MODEL, text, no_bos=True)
        chunk_tokens.append(
            {
                "chunk_id": ch["chunk_id"],
                "chapter": ch["chapter"],
                "page_numbers": ch["page_numbers"],
                "words": words,
                "chars": len(text),
                "utf8_bytes": len(text.encode("utf-8")),
                "gemma3_tokens": g_tok["token_count"],
                "gemma3_tok_per_word": round(g_tok["token_count"] / words, 2),
                "qwen25_tokens": q_tok["token_count"],
                "qwen25_tok_per_word": round(q_tok["token_count"] / words, 2),
                "ratio_qwen_over_gemma": round(q_tok["token_count"] / g_tok["token_count"], 2),
            }
        )

    model_bytes = GEMMA_MODEL.stat().st_size
    model_mib = round(model_bytes / (1024 * 1024), 2)
    port = 8090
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

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_file = LOG_PATH.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)

    try:
        load_sec = wait_for_server(base_url, proc, timeout_sec=90.0)
        ram_after_load = read_proc_memory_mb(proc.pid)

        # Clean baseline passage from verify_llm.py for apples-to-apples comparison
        clean_photosynthesis_passage = (
            "ಹಸಿರು ಎಲೆಗಳಲ್ಲಿ ಕ್ಲೋರೋಫಿಲ್‌ ಎಂಬ ಹಸಿರು ವರ್ಣದ್ರವ್ಯವಿದೆ. "
            "ಸೂರ್ಯನ ಬೆಳಕಿನ ಉಪಸ್ಥಿತಿಯಲ್ಲಿ ಎಲೆಗಳು ನೀರು ಮತ್ತು ಕಾರ್ಬನ್‌ ಡೈಆಕ್ಸೈಡ್‌ ಬಳಸಿ "
            "ಆಹಾರ (ಪಿಷ್ಟ) ತಯಾರಿಸುತ್ತವೆ. ಈ ಪ್ರಕ್ರಿಯೆಯನ್ನು ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಎನ್ನುತ್ತಾರೆ."
        )

        # Grounded tests using both clean baseline and real OCR textbook chunks
        tests: dict[str, object] = {}

        tests["direct_kannada_test"] = stream_chat_completion(
            base_url,
            messages=[
                {
                    "role": "system",
                    "content": "ನೀವು 6-8ನೇ ತರಗತಿ ವಿಜ್ಞಾನ ಶಿಕ್ಷಕರು. ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಸಂಕ್ಷಿಪ್ತವಾಗಿ ಉತ್ತರಿಸಿ.",
                },
                {
                    "role": "user",
                    "content": "ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಎಂದರೇನು? ಎರಡು ಸರಳ ಕನ್ನಡ ವಾಕ್ಯಗಳಲ್ಲಿ ತಿಳಿಸಿ.",
                },
            ],
            max_tokens=160,
            temperature=0.1,
        )

        tests["grounded_clean_photosynthesis_kn_sys"] = stream_chat_completion(
            base_url,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "ನೀವು ಕರ್ನಾಟಕ ಶಾಲಾ ವಿಜ್ಞಾನ ಶಿಕ್ಷಕರು. "
                        "ಕೆಳಗಿನ ಪಠ್ಯಪುಸ್ತಕ ಭಾಗವನ್ನು ಮಾತ್ರ ಬಳಸಿ ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ. "
                        "ಬೇರೆ ಭಾಷೆಯ ಪದಗಳನ್ನು ಬಳಸಬೇಡಿ."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"ಪಠ್ಯಪುಸ್ತಕ ಭಾಗ:\n{clean_photosynthesis_passage}\n\n"
                        "ಪ್ರಶ್ನೆ: ಎಲೆಗಳು ಆಹಾರ ತಯಾರಿಸಲು ಏನೇನು ಬಳಸುತ್ತವೆ?"
                    ),
                },
            ],
            max_tokens=200,
            temperature=0.1,
        )

        tests["grounded_ocr_class6_roots"] = stream_chat_completion(
            base_url,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "ನೀವು ಕರ್ನಾಟಕ 6-8ನೇ ತರಗತಿ ವಿಜ್ಞಾನ ಶಿಕ್ಷಕರು. "
                        "ನೀಡಿರುವ ಪಠ್ಯಪುಸ್ತಕ ಭಾಗದಲ್ಲಿರುವ ಮಾಹಿತಿಯನ್ನು ಮಾತ್ರ ಬಳಸಿ ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ. "
                        "ಪಠ್ಯದಲ್ಲಿ ಇಲ್ಲದ ವಿಷಯವನ್ನು ಸೇರಿಸಬೇಡಿ."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"ಪಠ್ಯಪುಸ್ತಕ ಭಾಗ ({chunks[0]['chapter']}):\n{chunks[0]['text']}\n\n"
                        f"ಪ್ರಶ್ನೆ: {questions[0]['query']}"
                    ),
                },
            ],
            max_tokens=240,
            temperature=0.1,
        )

        tests["grounded_ocr_class7_photosynthesis"] = stream_chat_completion(
            base_url,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "ನೀವು ಕರ್ನಾಟಕ 6-8ನೇ ತರಗತಿ ವಿಜ್ಞಾನ ಶಿಕ್ಷಕರು. "
                        "ನೀಡಿರುವ ಪಠ್ಯಪುಸ್ತಕ ಭಾಗದಲ್ಲಿರುವ ಮಾಹಿತಿಯನ್ನು ಮಾತ್ರ ಬಳಸಿ ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ. "
                        "ಪಠ್ಯದಲ್ಲಿ ಇಲ್ಲದ ವಿಷಯವನ್ನು ಸೇರಿಸಬೇಡಿ."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"ಪಠ್ಯಪುಸ್ತಕ ಭಾಗ ({chunks[1]['chapter']}):\n{chunks[1]['text']}\n\n"
                        f"ಪ್ರಶ್ನೆ: {questions[3]['query']}"
                    ),
                },
            ],
            max_tokens=240,
            temperature=0.1,
        )

        tests["grounded_ocr_class8_pressure"] = stream_chat_completion(
            base_url,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "ನೀವು ಕರ್ನಾಟಕ 6-8ನೇ ತರಗತಿ ವಿಜ್ಞಾನ ಶಿಕ್ಷಕರು. "
                        "ನೀಡಿರುವ ಪಠ್ಯಪುಸ್ತಕ ಭಾಗದಲ್ಲಿರುವ ಮಾಹಿತಿಯನ್ನು ಮಾತ್ರ ಬಳಸಿ ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ. "
                        "ಪಠ್ಯದಲ್ಲಿ ಇಲ್ಲದ ವಿಷಯವನ್ನು ಸೇರಿಸಬೇಡಿ."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"ಪಠ್ಯಪುಸ್ತಕ ಭಾಗ ({chunks[2]['chapter']}):\n{chunks[2]['text']}\n\n"
                        f"ಪ್ರಶ್ನೆ: {questions[4]['query']}"
                    ),
                },
            ],
            max_tokens=240,
            temperature=0.1,
        )

        tests["grounded_abstention_out_of_passage"] = stream_chat_completion(
            base_url,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "ನೀವು ಶಾಲಾ ವಿಜ್ಞಾನ ಶಿಕ್ಷಕರು. ನೀಡಿರುವ ಪಠ್ಯಪುಸ್ತಕ ಭಾಗವನ್ನು ಮಾತ್ರ ಬಳಸಿ ಉತ್ತರಿಸಿ. "
                        "ಪ್ರಶ್ನೆಗೆ ಉತ್ತರ ಪಠ್ಯಪುಸ್ತಕ ಭಾಗದಲ್ಲಿ ಇಲ್ಲದಿದ್ದರೆ, ನಿಖರವಾಗಿ 'ಈ ಪಠ್ಯಭಾಗದಲ್ಲಿ ಉತ್ತರ ಲಭ್ಯವಿಲ್ಲ.' ಎಂದು ಮಾತ್ರ ಉತ್ತರಿಸಿ. "
                        "ಸ್ವಂತವಾಗಿ ಊಹಿಸಿ ಉತ್ತರಿಸಬೇಡಿ."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"ಪಠ್ಯಪುಸ್ತಕ ಭಾಗ:\n{clean_photosynthesis_passage}\n\n"
                        "ಪ್ರಶ್ನೆ: ಗುರುತ್ವಾಕರ್ಷಣ ಬಲವನ್ನು ಕಂಡುಹಿಡಿದ ವಿಜ್ಞಾನಿ ಯಾರು?"
                    ),
                },
            ],
            max_tokens=120,
            temperature=0.1,
        )

        ram_after_infer = read_proc_memory_mb(proc.pid)

        report = {
            "source_repo": "ggml-org/gemma-3-1b-it-GGUF",
            "license": "gemma",
            "llama_server_path": str(LLAMA_SERVER),
            "model_path": str(GEMMA_MODEL),
            "model_size_bytes": model_bytes,
            "model_size_mib": model_mib,
            "gguf_metadata": gguf_meta,
            "threads": 2,
            "parallel_slots": 1,
            "context_size": ctx_size,
            "model_load_sec": load_sec,
            "ram_after_load_mb": ram_after_load,
            "ram_after_inference_mb": ram_after_infer,
            "token_counts_questions": question_tokens,
            "token_counts_chunks": chunk_tokens,
            "qa_tests": tests,
        }

        REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report to {REPORT_PATH}")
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
