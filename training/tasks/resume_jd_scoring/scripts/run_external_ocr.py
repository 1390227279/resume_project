#!/usr/bin/env python3
"""Run an external OCR baseline on the fixed matching benchmark images.

The output is JSONL compatible with run_text_baseline.py --source external_jsonl.
This script never modifies benchmark inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path("/root/resume/data/matching_benchmark")


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def run_tesseract(image: Path, command: str, lang: str, psm: int) -> str:
    completed = subprocess.run(
        [command, str(image), "stdout", "--psm", str(psm), "-l", lang],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def build_paddle(lang: str):
    from paddleocr import PaddleOCR

    return PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=False, show_log=False)


def run_paddle(engine: Any, image: Path) -> str:
    result = engine.ocr(str(image), cls=True)
    if not result or not result[0]:
        return ""
    lines: list[str] = []
    for item in result[0]:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            value = item[1]
            if isinstance(value, (list, tuple)) and value:
                lines.append(str(value[0]))
    return "\n".join(lines).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("tesseract", "paddleocr"), required=True)
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--lang", default="eng")
    parser.add_argument("--psm", type=int, default=3)
    parser.add_argument("--tesseract-cmd", default="tesseract")
    args = parser.parse_args()

    root = args.benchmark_root.resolve()
    rows = read_manifest(root / "manifests/resume_manifest.csv")
    rows = rows[args.offset :]
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise RuntimeError("no benchmark resumes selected")

    if args.method == "tesseract":
        command = shutil.which(args.tesseract_cmd) or args.tesseract_cmd
        if not Path(command).exists() and shutil.which(args.tesseract_cmd) is None:
            raise RuntimeError(f"tesseract command not found: {args.tesseract_cmd}")
        engine = None
    else:
        engine = build_paddle(args.lang)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, str]] = []
    written = 0
    started = time.perf_counter()
    with args.output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, 1):
            resume_id = row["resume_id"]
            image = root / row["image_path_or_pattern"]
            item_started = time.perf_counter()
            try:
                if not image.is_file():
                    raise FileNotFoundError(str(image))
                text = (
                    run_tesseract(image, command, args.lang, args.psm)
                    if args.method == "tesseract"
                    else run_paddle(engine, image)
                )
                payload = {
                    "resume_id": resume_id,
                    "raw_text": text,
                    "ocr_method": args.method,
                    "image_path": str(image),
                    "latency_seconds": round(time.perf_counter() - item_started, 4),
                }
                written += 1
            except Exception as exc:  # keep a complete row-level audit
                failures.append({"resume_id": resume_id, "error": repr(exc)})
                payload = {
                    "resume_id": resume_id,
                    "raw_text": "",
                    "ocr_method": args.method,
                    "image_path": str(image),
                    "latency_seconds": round(time.perf_counter() - item_started, 4),
                    "error": repr(exc),
                }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            print(
                f"sample={index}/{len(rows)} id={resume_id} "
                f"chars={len(payload['raw_text'])} error={payload.get('error', 'none')}",
                flush=True,
            )

    report = {
        "method": args.method,
        "benchmark_root": str(root),
        "sample_count": len(rows),
        "written_count": written,
        "failure_count": len(failures),
        "failures": failures,
        "output": str(args.output.resolve()),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
