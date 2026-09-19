#!/usr/bin/env python3
"""Run zero-shot DeepSeek-OCR on the English matching benchmark images."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
TASK_ROOT = SCRIPT_DIR.parent.parent / "resume_json_extraction"
EVAL_SCRIPT_DIR = TASK_ROOT / "scripts"
if str(EVAL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPT_DIR))

from evaluate_baseline import install_generation_guard, load_config  # noqa: E402


# DeepSeek-OCR's released zero-shot interface is calibrated for this short
# task prompt.  The longer extraction prompt belongs to the LoRA JSON task.
PROMPT = "Free OCR."


def load_manifest(path: Path, benchmark_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            resume_id = str(row.get("resume_id") or "").strip()
            rel_image = str(row.get("image_path_or_pattern") or "").strip()
            if not resume_id or not rel_image:
                raise RuntimeError(f"invalid manifest row: {row}")
            if resume_id in seen:
                raise RuntimeError(f"duplicate resume_id: {resume_id}")
            image_path = (benchmark_root / rel_image).resolve()
            if not image_path.is_file():
                raise RuntimeError(f"image is missing: {image_path}")
            seen.add(resume_id)
            rows.append({"resume_id": resume_id, "image_path": str(image_path)})
    if not rows:
        raise RuntimeError(f"manifest is empty: {path}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.output.exists():
        raise RuntimeError(f"output already exists: {args.output}")
    rows = load_manifest(args.manifest.resolve(), args.benchmark_root.resolve())
    if args.limit > 0:
        rows = rows[: args.limit]

    config = load_config(args.config.resolve())
    baseline = config["baseline"]
    inference = baseline["inference"]
    generation = dict(baseline["generation"])
    generation["json_completion_guard"] = False
    generation["json_suffix_repair"] = False

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    model_path = Path(baseline["base_model"]).resolve()
    dtype_name = str(inference["dtype"])
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(dtype_name)
    if dtype is None:
        raise RuntimeError(f"unsupported dtype: {dtype_name}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"loading_base_model={model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=dtype,
        _attn_implementation=str(inference["attention_implementation"]),
    ).eval().cuda()
    trace = install_generation_guard(model, tokenizer, generation, torch)
    torch.cuda.reset_peak_memory_stats()

    completed = 0
    failed = 0
    started_all = time.perf_counter()
    with args.output.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows, start=1):
            trace.clear()
            started = time.perf_counter()
            raw_text = ""
            error = None
            try:
                with torch.inference_mode():
                    raw_text = model.infer(
                        tokenizer,
                        prompt=f"<image>\n{PROMPT}",
                        image_file=row["image_path"],
                        output_path=str(args.output.parent / "model_scratch"),
                        base_size=int(inference["base_size"]),
                        image_size=int(inference["image_size"]),
                        crop_mode=bool(inference["crop_mode"]),
                        save_results=False,
                        test_compress=False,
                        eval_mode=True,
                    )
                raw_text = str(raw_text or "")
                completed += 1
            except Exception as exc:  # preserve per-sample failure and continue
                error = f"{type(exc).__name__}: {exc}"
                failed += 1

            result = {
                "resume_id": row["resume_id"],
                "raw_text": raw_text,
                "ocr_method": "deepseek_ocr_zero_shot",
                "image_path": row["image_path"],
                "output_tokens": len(tokenizer.encode(raw_text, add_special_tokens=False))
                if raw_text
                else 0,
                "generation_stop_reason": trace.get("stop_reason"),
                "generated_tokens": trace.get("generated_tokens"),
                "effective_max_new_tokens": trace.get("effective_max_new_tokens"),
                "truncated": bool(trace.get("limit_reached")),
                "latency_seconds": round(time.perf_counter() - started, 6),
                "error": error,
            }
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(
                f"sample={index}/{len(rows)} id={row['resume_id']} "
                f"chars={len(raw_text)} tokens={result['output_tokens']} "
                f"seconds={result['latency_seconds']:.2f} "
                f"error={error or 'none'}",
                flush=True,
            )
            torch.cuda.empty_cache()

    meta = {
        "version": 1,
        "ocr_method": "deepseek_ocr_zero_shot",
        "base_model": str(model_path),
        "adapter_dir": None,
        "prompt": PROMPT,
        "device": args.device,
        "sample_count": len(rows),
        "completed": completed,
        "failed": failed,
        "elapsed_seconds": round(time.perf_counter() - started_all, 3),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2),
    }
    meta_path = args.output.with_suffix(args.output.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"output={args.output}")
    print("DEEPSEEK_OCR_ZERO_SHOT_OK")
    del model, tokenizer
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
