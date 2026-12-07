#!/usr/bin/env python3
"""Verify standalone llama.cpp + Qwen2.5-0.5B-Instruct Q4_K_M on Kannada science prompts.

Launches llama-server locally, waits for model load, measures RAM usage
(VmRSS / VmHWM from /proc/<pid>/status), streams responses to measure exact
time-to-first-token (TTFT) and tokens/sec, and writes a JSON verification
report under data/eval/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LLAMA_DIR = PROJECT_ROOT / "tools" / "llama.cpp" / "llama-b13024"
LLAMA_SERVER = LLAMA_DIR / "llama-server"
MODEL_PATH = PROJECT_ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "llm_verify_0.5b.json"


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


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout_sec: float = 60.0) -> float:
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
    max_tokens: int = 160,
    temperature: float = 0.1,
) -> dict:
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

    with urllib.request.urlopen(req, timeout=180) as resp:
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
        "ttft_sec": ttft_sec if ttft_sec is not None else total_sec,
        "total_sec": total_sec,
        "prompt_tokens": prompt_n,
        "generated_tokens": pred_n,
        "prompt_tok_per_sec": prompt_tok_per_sec,
        "generation_tok_per_sec": gen_tok_per_sec,
    }


def main() -> int:
    """Run Phase 4.1 verification on Qwen2.5-0.5B-Instruct Q4_K_M."""
    if not LLAMA_SERVER.exists():
        print(f"Error: llama-server not found at {LLAMA_SERVER}", file=sys.stderr)
        return 1
    if not MODEL_PATH.exists():
        print(f"Error: model not found at {MODEL_PATH}", file=sys.stderr)
        return 1

    model_bytes = MODEL_PATH.stat().st_size
    model_mib = round(model_bytes / (1024 * 1024), 2)
    port = 8089
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    cmd = [
        str(LLAMA_SERVER),
        "-m",
        str(MODEL_PATH),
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

    log_path = PROJECT_ROOT / "data" / "eval" / "llama_server_verify.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")

    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
    )

    try:
        load_sec = wait_for_server(base_url, proc, timeout_sec=60.0)
        ram_after_load = read_proc_memory_mb(proc.pid)

        # Test 1: Short direct Kannada science question
        direct_test = stream_chat_completion(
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
            max_tokens=150,
            temperature=0.1,
        )

        # Test 2: Grounded Kannada passage question (using actual Class 7 text)
        sample_passage = (
            "ಹಸಿರು ಎಲೆಗಳಲ್ಲಿ ಕ್ಲೋರೋಫಿಲ್‌ ಎಂಬ ಹಸಿರು ವರ್ಣದ್ರವ್ಯವಿದೆ. "
            "ಸೂರ್ಯನ ಬೆಳಕಿನ ಉಪಸ್ಥಿತಿಯಲ್ಲಿ ಎಲೆಗಳು ನೀರು ಮತ್ತು ಕಾರ್ಬನ್‌ ಡೈಆಕ್ಸೈಡ್‌ ಬಳಸಿ "
            "ಆಹಾರ (ಪಿಷ್ಟ) ತಯಾರಿಸುತ್ತವೆ. ಈ ಪ್ರಕ್ರಿಯೆಯನ್ನು ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಎನ್ನುತ್ತಾರೆ."
        )
        grounded_test = stream_chat_completion(
            base_url,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "ನೀವು ಕರ್ನಾಟಕ ಶಾಲಾ ವಿಜ್ಞಾನ ಶಿಕ್ಷಕರು. "
                        "ಕೆಳಗಿನ ಪಠ್ಯಪುಸ್ತಕ ಭಾಗವನ್ನು ಮಾತ್ರ ಬಳಸಿ ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"ಪಠ್ಯಪುಸ್ತಕ ಭಾಗ:\n{sample_passage}\n\n"
                        "ಪ್ರಶ್ನೆ: ಎಲೆಗಳು ಆಹಾರ ತಯಾರಿಸಲು ಏನೇನು ಬಳಸುತ್ತವೆ?"
                    ),
                },
            ],
            max_tokens=300,
            temperature=0.1,
        )

        # Test 3: Grounded passage with English system instruction (Qwen2.5 prefers English system prompt)
        grounded_en_sys_test = stream_chat_completion(
            base_url,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a school Science tutor. Answer the student's question in simple Kannada "
                        "using ONLY the provided textbook passage. Do not repeat the question."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Textbook passage:\n{sample_passage}\n\n"
                        "Question: ಎಲೆಗಳು ಆಹಾರ ತಯಾರಿಸಲು ಏನೇನು ಬಳಸುತ್ತವೆ?\n"
                        "Answer in Kannada:"
                    ),
                },
            ],
            max_tokens=300,
            temperature=0.1,
        )

        ram_after_infer = read_proc_memory_mb(proc.pid)

        report = {
            "llama_server_path": str(LLAMA_SERVER),
            "model_path": str(MODEL_PATH),
            "model_size_bytes": model_bytes,
            "model_size_mib": model_mib,
            "threads": 2,
            "parallel_slots": 1,
            "context_size": 2048,
            "model_load_sec": load_sec,
            "ram_after_load_mb": ram_after_load,
            "ram_after_inference_mb": ram_after_infer,
            "direct_kannada_test": direct_test,
            "grounded_kannada_test": grounded_test,
            "grounded_english_system_test": grounded_en_sys_test,
        }

        REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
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
