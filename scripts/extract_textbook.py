#!/usr/bin/env python3
"""Offline Kannada textbook OCR extraction pipeline.

Converts PDF pages into storage-efficient JPEG images using Poppler (pdftoppm)
and extracts Kannada text using Tesseract (-l kan) one page at a time so RAM
usage stays low on 8 GB systems. Supports resuming interrupted runs and
generates per-page text files, a combined textbook file, JSONL records, and
a processing report (report.json).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEXTBOOKS_DIR = PROJECT_ROOT / "textbooks"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "ocr"


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_required_tools() -> None:
    """Verify that required Poppler and Tesseract binaries are installed."""
    missing: list[str] = []
    for cmd in ("pdfinfo", "pdftoppm", "tesseract"):
        result = subprocess.run(
            ["which", cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            missing.append(cmd)
    if missing:
        raise RuntimeError(
            f"Missing required system tools: {', '.join(missing)}. "
            "Please install poppler-utils and tesseract-ocr (with tesseract-ocr-kan)."
        )


def find_textbooks(textbooks_dir: Path) -> list[Path]:
    """Find all valid PDF files inside the textbooks directory."""
    if not textbooks_dir.exists():
        return []
    pdfs = [
        path
        for path in textbooks_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf" and not path.name.startswith(".")
    ]
    return sorted(pdfs)


def normalize_number_token(value: str | None) -> str | None:
    """Extract digits from strings like '6', 'class6', or 'Part 1'."""
    if not value:
        return None
    match = re.search(r"\d+", value)
    return match.group(0) if match else value.strip().lower()


def parse_book_metadata(pdf_path: Path, textbooks_root: Path) -> dict[str, str | None]:
    """Extract class, part, display name, and safe output slug for a PDF."""
    stem = pdf_path.stem.strip()
    try:
        rel_parts = pdf_path.relative_to(textbooks_root).parts
        class_dir = rel_parts[0] if len(rel_parts) > 1 else ""
    except ValueError:
        class_dir = pdf_path.parent.name

    class_match = re.search(r"(\d+)", class_dir) or re.search(r"^(\d+)", stem)
    class_num = class_match.group(1) if class_match else None
    class_label = f"class{class_num}" if class_num else (class_dir or "unknown")

    part_match = re.search(r"part\s*[-_]?\s*(\d+)", stem, re.IGNORECASE)
    part_num = part_match.group(1) if part_match else None

    book_slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    return {
        "textbook_name": stem,
        "book_slug": book_slug,
        "class_num": class_num,
        "class_label": class_label,
        "part": part_num,
    }


def select_textbooks(
    all_pdfs: list[Path],
    textbooks_root: Path,
    pdf_arg: str | None,
    class_arg: str | None,
    part_arg: str | None,
    process_all: bool,
) -> list[Path]:
    """Select which textbook PDFs to process based on CLI options."""
    if pdf_arg:
        candidate = Path(pdf_arg)
        if not candidate.is_absolute():
            candidate = (PROJECT_ROOT / candidate).resolve()
        if not candidate.exists() or candidate.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"Textbook PDF not found: {candidate}")
        return [candidate]

    if not process_all and not class_arg and not part_arg:
        raise ValueError(
            "Please specify a target textbook using --pdf, --class/--part, or --all."
        )

    want_class = normalize_number_token(class_arg)
    want_part = normalize_number_token(part_arg)

    selected: list[Path] = []
    for pdf_path in all_pdfs:
        meta = parse_book_metadata(pdf_path, textbooks_root)
        if want_class and meta["class_num"] != want_class:
            continue
        if want_part and meta["part"] != want_part:
            continue
        selected.append(pdf_path)

    return selected


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return the total page count of a PDF using pdfinfo."""
    result = subprocess.run(
        ["pdfinfo", str(pdf_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"pdfinfo failed: {result.stderr.strip()}")

    for line in result.stdout.splitlines():
        match = re.match(r"^\s*Pages:\s+(\d+)\s*$", line)
        if match:
            return int(match.group(1))
    raise RuntimeError(f"Could not determine page count for {pdf_path.name}")


def render_page_to_jpeg(
    pdf_path: Path,
    page_num: int,
    image_path: Path,
    dpi: int,
    jpeg_quality: int,
    timeout_sec: int,
) -> None:
    """Render a single PDF page to a compressed JPEG image using pdftoppm."""
    prefix = image_path.with_suffix("")
    cmd = [
        "pdftoppm",
        "-jpeg",
        "-jpegopt",
        f"quality={jpeg_quality}",
        "-r",
        str(dpi),
        "-f",
        str(page_num),
        "-l",
        str(page_num),
        "-singlefile",
        str(pdf_path),
        str(prefix),
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"pdftoppm error (code {result.returncode}): {result.stderr.strip()}")
    if not image_path.exists() or image_path.stat().st_size == 0:
        raise RuntimeError(f"Rendered image missing or empty: {image_path}")


def run_tesseract_ocr(
    image_path: Path,
    lang: str,
    psm: int,
    timeout_sec: int,
) -> str:
    """Run Tesseract OCR on a single image and return extracted UTF-8 text."""
    cmd = [
        "tesseract",
        str(image_path),
        "stdout",
        "-l",
        lang,
        "--psm",
        str(psm),
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"tesseract error (code {result.returncode}): {result.stderr.strip()}")

    cleaned_lines = [line.rstrip() for line in result.stdout.replace("\r\n", "\n").splitlines()]
    return "\n".join(cleaned_lines).strip()


def save_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON atomically via a temporary file to prevent corruption on interrupt."""
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def load_existing_report(report_path: Path) -> dict:
    """Load an existing report.json if present and valid, otherwise return an empty dict."""
    if not report_path.exists():
        return {}
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def build_combined_outputs(
    meta: dict[str, str | None],
    total_pages: int,
    page_texts_dir: Path,
    combined_txt_path: Path,
    combined_jsonl_path: Path,
) -> None:
    """Assemble per-page OCR text files into one combined .txt and one .jsonl file."""
    txt_chunks: list[str] = []
    jsonl_lines: list[str] = []

    for page_num in range(1, total_pages + 1):
        page_file = page_texts_dir / f"page_{page_num:03d}.txt"
        if not page_file.exists():
            continue
        text = page_file.read_text(encoding="utf-8").strip()

        header = (
            f"{'=' * 80}\n"
            f"Textbook: {meta['textbook_name']} | "
            f"Class: {meta['class_label']} | "
            f"Part: {meta['part'] or 'N/A'} | "
            f"Page: {page_num}\n"
            f"{'=' * 80}"
        )
        txt_chunks.append(f"{header}\n{text}\n")

        record = {
            "textbook": meta["textbook_name"],
            "class": meta["class_label"],
            "part": meta["part"],
            "page": page_num,
            "char_count": len(text),
            "text": text,
        }
        jsonl_lines.append(json.dumps(record, ensure_ascii=False))

    combined_txt_path.write_text("\n".join(txt_chunks), encoding="utf-8")
    combined_jsonl_path.write_text(
        "\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""),
        encoding="utf-8",
    )


def build_report_payload(
    meta: dict[str, str | None],
    pdf_path: Path,
    total_pages: int,
    pages_state: dict[str, dict],
    started_at: str,
    finished_at: str | None,
    run_stats: dict[str, int],
    output_paths: dict[str, str],
) -> dict:
    """Build the structured report.json payload summarizing page states."""
    completed_pages: list[int] = []
    failed_pages: list[dict] = []

    for page_num in range(1, total_pages + 1):
        entry = pages_state.get(str(page_num))
        if not entry:
            continue
        if entry.get("status") == "completed":
            completed_pages.append(page_num)
        elif entry.get("status") == "failed":
            failed_pages.append({"page": page_num, "error": entry.get("error", "Unknown error")})

    return {
        "textbook_name": meta["textbook_name"],
        "book_slug": meta["book_slug"],
        "class": meta["class_label"],
        "part": meta["part"],
        "source_pdf": str(pdf_path),
        "total_pages": total_pages,
        "completed_pages_count": len(completed_pages),
        "failed_pages_count": len(failed_pages),
        "pending_pages_count": total_pages - len(completed_pages) - len(failed_pages),
        "last_run": {
            "started_at": started_at,
            "finished_at": finished_at,
            "newly_completed": run_stats["newly_completed"],
            "skipped_already_done": run_stats["skipped"],
            "failed_in_run": run_stats["failed"],
        },
        "completed_pages": completed_pages,
        "failed_pages": failed_pages,
        "output_files": output_paths,
        "pages": pages_state,
    }


def is_page_completed(
    page_key: str,
    pages_state: dict[str, dict],
    text_path: Path,
) -> bool:
    """Return True if a page already completed OCR and its text file exists."""
    entry = pages_state.get(page_key, {})
    return entry.get("status") == "completed" and text_path.exists()


def process_textbook(
    pdf_path: Path,
    textbooks_root: Path,
    output_root: Path,
    dpi: int,
    jpeg_quality: int,
    lang: str,
    psm: int,
    timeout_sec: int,
    max_pages: int | None,
) -> dict:
    """Run page-by-page OCR with resume support on one textbook PDF."""
    meta = parse_book_metadata(pdf_path, textbooks_root)
    book_dir = output_root / str(meta["book_slug"])
    pages_dir = book_dir / "pages"
    page_texts_dir = book_dir / "page_texts"
    pages_dir.mkdir(parents=True, exist_ok=True)
    page_texts_dir.mkdir(parents=True, exist_ok=True)

    combined_txt_path = book_dir / f"{meta['book_slug']}.txt"
    combined_jsonl_path = book_dir / f"{meta['book_slug']}.jsonl"
    report_path = book_dir / "report.json"

    output_paths = {
        "combined_txt": str(combined_txt_path),
        "combined_jsonl": str(combined_jsonl_path),
        "pages_dir": str(pages_dir),
        "page_texts_dir": str(page_texts_dir),
        "report_json": str(report_path),
    }

    total_pages = get_pdf_page_count(pdf_path)
    target_pages = min(total_pages, max_pages) if max_pages else total_pages

    existing_report = load_existing_report(report_path)
    pages_state: dict[str, dict] = existing_report.get("pages", {})
    if not isinstance(pages_state, dict):
        pages_state = {}

    started_at = utc_now_iso()
    run_stats = {"newly_completed": 0, "skipped": 0, "failed": 0}

    print(f"\n=== Processing: {meta['textbook_name']} ({total_pages} pages) ===", flush=True)
    print(f"Source PDF : {pdf_path}", flush=True)
    print(f"Output Dir : {book_dir}", flush=True)
    print(f"Settings   : lang={lang}, dpi={dpi}, psm={psm}", flush=True)

    interrupted = False
    try:
        for page_num in range(1, target_pages + 1):
            page_key = str(page_num)
            image_path = pages_dir / f"page_{page_num:03d}.jpg"
            text_path = page_texts_dir / f"page_{page_num:03d}.txt"

            if is_page_completed(page_key, pages_state, text_path):
                run_stats["skipped"] += 1
                print(
                    f"[{page_num:3d}/{target_pages}] Page {page_num:03d}: SKIPPED (already completed)",
                    flush=True,
                )
                continue

            page_start = time.monotonic()
            try:
                if not image_path.exists() or image_path.stat().st_size == 0:
                    render_page_to_jpeg(
                        pdf_path=pdf_path,
                        page_num=page_num,
                        image_path=image_path,
                        dpi=dpi,
                        jpeg_quality=jpeg_quality,
                        timeout_sec=timeout_sec,
                    )

                extracted_text = run_tesseract_ocr(
                    image_path=image_path,
                    lang=lang,
                    psm=psm,
                    timeout_sec=timeout_sec,
                )
                text_path.write_text(
                    extracted_text + ("\n" if extracted_text else ""),
                    encoding="utf-8",
                )
                elapsed = round(time.monotonic() - page_start, 2)
                char_count = len(extracted_text)

                pages_state[page_key] = {
                    "status": "completed",
                    "char_count": char_count,
                    "duration_sec": elapsed,
                    "image_file": image_path.name,
                    "text_file": text_path.name,
                    "error": None,
                }
                run_stats["newly_completed"] += 1
                print(
                    f"[{page_num:3d}/{target_pages}] Page {page_num:03d}: OK "
                    f"({char_count} chars, {elapsed:.2f}s)",
                    flush=True,
                )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                elapsed = round(time.monotonic() - page_start, 2)
                err_msg = str(exc).strip() or exc.__class__.__name__
                pages_state[page_key] = {
                    "status": "failed",
                    "char_count": 0,
                    "duration_sec": elapsed,
                    "image_file": image_path.name if image_path.exists() else None,
                    "text_file": None,
                    "error": err_msg,
                }
                run_stats["failed"] += 1
                print(
                    f"[{page_num:3d}/{target_pages}] Page {page_num:03d}: FAILED ({err_msg})",
                    flush=True,
                )

            interim_report = build_report_payload(
                meta=meta,
                pdf_path=pdf_path,
                total_pages=total_pages,
                pages_state=pages_state,
                started_at=started_at,
                finished_at=None,
                run_stats=run_stats,
                output_paths=output_paths,
            )
            save_json_atomic(report_path, interim_report)

    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted by user! Saving progress so completed pages can be resumed...", flush=True)

    build_combined_outputs(
        meta=meta,
        total_pages=total_pages,
        page_texts_dir=page_texts_dir,
        combined_txt_path=combined_txt_path,
        combined_jsonl_path=combined_jsonl_path,
    )

    final_report = build_report_payload(
        meta=meta,
        pdf_path=pdf_path,
        total_pages=total_pages,
        pages_state=pages_state,
        started_at=started_at,
        finished_at=utc_now_iso(),
        run_stats=run_stats,
        output_paths=output_paths,
    )
    save_json_atomic(report_path, final_report)

    print("\n--- Processing Summary ---", flush=True)
    print(f"Textbook        : {final_report['textbook_name']}", flush=True)
    print(f"Total pages     : {final_report['total_pages']}", flush=True)
    print(f"Completed pages : {final_report['completed_pages_count']}", flush=True)
    print(f"Failed pages    : {final_report['failed_pages_count']}", flush=True)
    print(
        f"This run        : {run_stats['newly_completed']} newly completed, "
        f"{run_stats['skipped']} skipped, {run_stats['failed']} failed",
        flush=True,
    )
    print(f"Combined text   : {combined_txt_path}", flush=True)
    print(f"Report JSON     : {report_path}", flush=True)

    if interrupted:
        sys.exit(130)
    return final_report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for extract_textbook.py."""
    parser = argparse.ArgumentParser(
        description="Extract Kannada textbook text from PDFs using Poppler + Tesseract OCR."
    )
    parser.add_argument(
        "--pdf",
        help="Path to a specific textbook PDF (absolute or relative to project root).",
    )
    parser.add_argument(
        "--class",
        dest="class_num",
        help="Filter textbooks by class number (e.g., 6, 7, or 8).",
    )
    parser.add_argument(
        "--part",
        help="Filter textbooks by part number (e.g., 1 or 2).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all PDFs found in the textbooks/ folder.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Rendering DPI for PDF-to-JPEG conversion (default: 200).",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=85,
        help="JPEG compression quality 1-100 (default: 85).",
    )
    parser.add_argument(
        "--lang",
        default="kan",
        help="Tesseract OCR language code (default: kan).",
    )
    parser.add_argument(
        "--psm",
        type=int,
        default=3,
        help="Tesseract page segmentation mode (default: 3).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Per-page subprocess timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional limit on number of pages to process (for testing).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered textbook PDFs and exit without running OCR.",
    )
    return parser


def main() -> int:
    """Entry point for the textbook OCR extractor."""
    parser = build_arg_parser()
    args = parser.parse_args()

    all_pdfs = find_textbooks(DEFAULT_TEXTBOOKS_DIR)
    if args.list:
        print(f"Found {len(all_pdfs)} textbook PDF(s) in {DEFAULT_TEXTBOOKS_DIR}:")
        for pdf in all_pdfs:
            meta = parse_book_metadata(pdf, DEFAULT_TEXTBOOKS_DIR)
            print(f"  - [{meta['class_label']} | Part {meta['part'] or '?'}] {pdf}")
        return 0

    check_required_tools()

    try:
        selected_pdfs = select_textbooks(
            all_pdfs=all_pdfs,
            textbooks_root=DEFAULT_TEXTBOOKS_DIR,
            pdf_arg=args.pdf,
            class_arg=args.class_num,
            part_arg=args.part,
            process_all=args.all,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not selected_pdfs:
        print("Error: No matching textbook PDFs found.", file=sys.stderr)
        return 1

    overall_failed = 0
    for pdf_path in selected_pdfs:
        report = process_textbook(
            pdf_path=pdf_path,
            textbooks_root=DEFAULT_TEXTBOOKS_DIR,
            output_root=DEFAULT_OUTPUT_ROOT,
            dpi=args.dpi,
            jpeg_quality=args.jpeg_quality,
            lang=args.lang,
            psm=args.psm,
            timeout_sec=args.timeout,
            max_pages=args.max_pages,
        )
        overall_failed += report["failed_pages_count"]

    return 0 if overall_failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
