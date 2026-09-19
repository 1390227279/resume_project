#!/usr/bin/env python3
"""Evaluate zero-shot or V3 DeepSeek-OCR JSON extraction on the matching benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
TASK_ROOT = SCRIPT_DIR.parent.parent / "resume_json_extraction"
if str(TASK_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(TASK_ROOT / "scripts"))

from evaluate_baseline import install_generation_guard, load_config  # noqa: E402
from metrics_v2 import (  # noqa: E402
    evaluate_resume_v2,
    parse_prediction_v2,
    summarize_records_v2,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.output_jsonl.exists() or args.output_summary.exists():
        raise RuntimeError("output file already exists")
    root = args.benchmark_root.resolve()
    config = load_config(args.config.resolve())
    baseline = config["baseline"]
    inference = baseline["inference"]
    generation = dict(baseline["generation"])
    generation["json_completion_guard"] = False
    generation["json_suffix_repair"] = False
    prompt = args.prompt.strip() or str(config["prompt"]).strip()

    rows = read_csv(root / "manifests/resume_manifest.csv")
    if args.limit > 0:
        rows = rows[: args.limit]
    for row in rows:
        image = (root / row["image_path_or_pattern"]).resolve()
        target = (root / row["gt_json_file"]).resolve()
        if not image.is_file() or not target.is_file():
            raise RuntimeError(f"benchmark files missing for {row['resume_id']}")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    model_path = Path(baseline["base_model"]).resolve()
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(
        str(inference["dtype"])
    )
    if dtype is None:
        raise RuntimeError(f"unsupported dtype: {inference['dtype']}")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)

    print(f"loading_base_model={model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    base_model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=dtype,
        _attn_implementation=str(inference["attention_implementation"]),
    ).eval().cuda()
    model = base_model
    adapter_holder = None
    if args.adapter_dir:
        adapter_holder = PeftModel.from_pretrained(
            base_model, args.adapter_dir.resolve(), is_trainable=False
        ).eval()
        model = adapter_holder.get_base_model().eval()
        print(f"loaded_adapter={args.adapter_dir.resolve()}")
    trace = install_generation_guard(model, tokenizer, generation, torch)
    torch.cuda.reset_peak_memory_stats()
    records: list[dict[str, Any]] = []
    started_all = time.perf_counter()
    with args.output_jsonl.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows, start=1):
            image_path = (root / row["image_path_or_pattern"]).resolve()
            gold = json.loads((root / row["gt_json_file"]).read_text(encoding="utf-8"))
            started = time.perf_counter()
            trace.clear()
            raw_output = ""
            inference_error = None
            try:
                with torch.inference_mode():
                    raw_output = model.infer(
                        tokenizer,
                        prompt=f"<image>\n{prompt}",
                        image_file=str(image_path),
                        output_path=str(args.output_jsonl.parent / "model_scratch"),
                        base_size=int(inference["base_size"]),
                        image_size=int(inference["image_size"]),
                        crop_mode=bool(inference["crop_mode"]),
                        save_results=False,
                        test_compress=False,
                        eval_mode=True,
                    )
                raw_output = str(raw_output or "")
                if not trace:
                    raise RuntimeError("Generation guard was not invoked")
            except Exception as exc:
                inference_error = f"{type(exc).__name__}: {exc}"
            parsed = parse_prediction_v2(raw_output)
            counts = None
            if parsed.schema_valid and parsed.value is not None:
                counts = evaluate_resume_v2(parsed.value, gold)
            record = {
                "resume_id": row["resume_id"],
                "image_path": str(image_path),
                "raw_output": raw_output,
                "parsed_output": parsed.value,
                "json_parse_ok": parsed.json_parse_ok,
                "schema_valid": parsed.schema_valid,
                "error": inference_error or parsed.error,
                "counts": counts,
                "output_tokens": len(tokenizer.encode(raw_output, add_special_tokens=False))
                if raw_output
                else 0,
                "generation_stop_reason": trace.get("stop_reason"),
                "truncated": bool(trace.get("limit_reached")),
                "latency_seconds": round(time.perf_counter() - started, 6),
            }
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(
                f"sample={index}/{len(rows)} id={row['resume_id']} "
                f"json={parsed.json_parse_ok} schema={parsed.schema_valid} "
                f"tokens={record['output_tokens']} seconds={record['latency_seconds']:.2f} "
                f"error={record['error'] or 'none'}",
                flush=True,
            )
            torch.cuda.empty_cache()

    summary = summarize_records_v2(records, include_safe_normalization=False)
    summary.update(
        {
            "condition": "v3_adapter" if args.adapter_dir else "deepseek_zero_shot",
            "base_model": str(model_path),
            "adapter_dir": str(args.adapter_dir.resolve()) if args.adapter_dir else None,
            "generation": generation,
            "config": str(args.config.resolve()),
            "latency_seconds_mean": sum(r["latency_seconds"] for r in records) / len(records),
            "latency_seconds_max": max(r["latency_seconds"] for r in records),
            "truncation_rate": sum(bool(r["truncated"]) for r in records) / len(records),
            "failure_counts": {
                str(error): sum(r.get("error") == error for r in records)
                for error in sorted({r.get("error") for r in records if r.get("error")})
            },
            "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2),
            "elapsed_seconds": round(time.perf_counter() - started_all, 3),
        }
    )
    args.output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"predictions={args.output_jsonl}")
    print(f"summary={args.output_summary}")
    print("DEEPSEEK_JSON_BENCHMARK_OK")
    del model, base_model, tokenizer
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
