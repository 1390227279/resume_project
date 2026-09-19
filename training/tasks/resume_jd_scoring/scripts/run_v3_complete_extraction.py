#!/usr/bin/env python3
"""Complete the V3 extraction chain using cached first attempts, without GT inputs."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parent.parent.parent / "resume_json_extraction"
sys.path.insert(0, str(TASK_ROOT / "scripts"))
from evaluate_baseline import install_generation_guard, load_config
from metrics_v2 import (
    normalize_resume_shape_v2,
    parse_prediction_v2,
    repair_incomplete_json_object,
)

SHORT_PROMPT = (
    "Extract visible resume facts into the required resume JSON schema. "
    "Missing facts must be empty. Return one JSON object only."
)
TEXT_PROMPT = "Free OCR."


def recover_resume(text):
    parsed = parse_prediction_v2(text)
    value = parsed.value
    suffix = ""
    if value is None:
        value, suffix = repair_incomplete_json_object(text)
    # Arbitrary JSON or an inner list item must not become an empty resume.
    if not isinstance(value, dict) or not isinstance(value.get("basics"), dict):
        return None, {"error": parsed.error or "NOT_A_RESUME_OBJECT"}
    if not any(key in value for key in ("work", "education", "projects", "skills")):
        return None, {"error": "NOT_A_RESUME_OBJECT"}
    normalized, actions = normalize_resume_shape_v2(value)
    return normalized, {
        "suffix_repair_applied": bool(suffix),
        "appended_suffix": suffix,
        "normalization_actions": actions,
    }


def ensure_gpu_idle(device):
    uuids = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    selected = next(
        (line.split(",", 1)[1].strip() for line in uuids.splitlines()
         if line.split(",", 1)[0].strip() == str(device)), None
    )
    if selected is None:
        raise RuntimeError(f"GPU {device} does not exist")
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader"], text=True
    )
    busy = [line for line in apps.splitlines() if line.split(",", 1)[0].strip() == selected]
    if busy:
        raise RuntimeError(f"GPU {device} is occupied; refusing to load model: {busy}")
    return selected


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-root", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--seed-jsonl", type=Path, required=True)
    p.add_argument("--seed-summary", type=Path, required=True)
    p.add_argument("--output-jsonl", type=Path, required=True)
    p.add_argument("--output-summary", type=Path, required=True)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--fresh-first-attempts", action="store_true")
    args = p.parse_args()
    root = args.benchmark_root.resolve()
    config = load_config(args.config.resolve())
    baseline = config["baseline"]
    seed_summary = json.loads(args.seed_summary.read_text(encoding="utf-8"))
    if Path(seed_summary["adapter_dir"]).resolve() != args.adapter_dir.resolve():
        raise RuntimeError("Cached output Adapter differs from selected Adapter")
    if Path(seed_summary["base_model"]).resolve() != Path(baseline["base_model"]).resolve():
        raise RuntimeError("Cached output base model differs from selected base model")
    with (root / "manifests/resume_manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    seeds = {}
    for line in args.seed_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record["resume_id"] in seeds:
                raise RuntimeError("Duplicate cached resume ID")
            seeds[record["resume_id"]] = record
    if set(seeds) != {row["resume_id"] for row in rows}:
        raise RuntimeError("Cache must cover exactly the benchmark resume IDs")
    prepared = []
    for row in rows:
        seed = seeds[row["resume_id"]]
        image = (root / row["image_path_or_pattern"]).resolve()
        if not image.is_file() or Path(seed["image_path"]).resolve() != image:
            raise RuntimeError(f"Image mismatch/missing for {row['resume_id']}")
        value, diagnostics = recover_resume(seed.get("raw_output") or "")
        prepared.append((row, seed, image, value, diagnostics))
    pending = len(prepared) if args.fresh_first_attempts else sum(value is None for _, _, _, value, _ in prepared)
    print(f"resumes={len(prepared)} cpu_recovered_json={len(prepared)-pending} gpu_pending={pending}", flush=True)
    if args.validate_only:
        print("V3_COMPLETE_CHAIN_INPUTS_OK")
        return 0
    if args.output_jsonl.exists() or args.output_summary.exists():
        raise RuntimeError("Output already exists; previous results will not be overwritten")
    model = tokenizer = torch = trace = adapter_holder = None
    selected_uuid = None
    if pending:
        selected_uuid = ensure_gpu_idle(args.device)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from peft import PeftModel
        from transformers import AutoModel, AutoTokenizer
        settings = baseline["inference"]
        tokenizer = AutoTokenizer.from_pretrained(
            baseline["base_model"], trust_remote_code=True, local_files_only=True
        )
        base = AutoModel.from_pretrained(
            baseline["base_model"], trust_remote_code=True, local_files_only=True,
            use_safetensors=True, torch_dtype=torch.float16,
            _attn_implementation=settings["attention_implementation"],
        ).eval().cuda()
        adapter_holder = PeftModel.from_pretrained(base, args.adapter_dir.resolve(), is_trainable=False).eval()
        # infer() is bound to the underlying OCR model, so patch that object's generate().
        model = adapter_holder.get_base_model().eval()
        generation = dict(baseline["generation"])
        generation["json_completion_guard"] = False
        generation["json_suffix_repair"] = False
        trace = install_generation_guard(model, tokenizer, generation, torch)
        torch.cuda.reset_peak_memory_stats()

    def infer(image, prompt, kind):
        began = time.perf_counter()
        trace.clear()
        settings = baseline["inference"]
        try:
            with torch.inference_mode():
                from contextlib import nullcontext
                # JSON uses V3; text fallback uses the same OCR base with its JSON Adapter disabled.
                context = adapter_holder.disable_adapter() if kind == "ocr_text_fallback" else nullcontext()
                with context:
                    output = model.infer(
                        tokenizer, prompt=f"<image>\n{prompt}", image_file=str(image),
                        output_path=str(args.output_jsonl.parent / "model_scratch"),
                        base_size=int(settings["base_size"]), image_size=int(settings["image_size"]),
                        crop_mode=bool(settings["crop_mode"]), save_results=False,
                        test_compress=False, eval_mode=True,
                    )
            if not trace:
                raise RuntimeError("Generation guard was not invoked")
            output = str(output or "")
            error = None
        except Exception as exc:
            output = ""
            error = f"{type(exc).__name__}: {exc}"
        return output, {
            "kind": kind, "raw_output": output, "error": error,
            "latency_seconds": time.perf_counter() - began,
            "output_tokens": len(tokenizer.encode(output, add_special_tokens=False)),
            "stop_reason": trace.get("stop_reason"),
            "truncated": bool(trace.get("limit_reached")),
            "adapter_disabled": kind == "ocr_text_fallback",
        }

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    failures = []
    with args.output_jsonl.open("x", encoding="utf-8") as f:
        for index, (row, seed, image, value, diagnostics) in enumerate(prepared, 1):
            source = "direct_json"
            attempts = []
            fallback_text = ""
            initial_latency = seed.get("latency_seconds", 0)
            if args.fresh_first_attempts:
                initial, attempt = infer(image, str(config["prompt"]), "direct_json")
                attempts.append(attempt)
                value, diagnostics = recover_resume(initial)
                initial_latency = attempt["latency_seconds"]
            if value is None:
                retry, attempt = infer(image, SHORT_PROMPT, "short_json_retry")
                attempts.append(attempt)
                value, diagnostics = recover_resume(retry)
                source = "short_prompt_json"
                if value is None:
                    fallback_text, attempt = infer(image, TEXT_PROMPT, "ocr_text_fallback")
                    attempts.append(attempt)
                    source = "ocr_raw_text" if fallback_text.strip() else "failed"
            extra_seconds = sum(a["latency_seconds"] for a in attempts if a["kind"] != "direct_json")
            record = {
                "resume_id": row["resume_id"], "image_path": str(image),
                "selected_source": source, "parsed_output": value,
                "fallback_raw_text": fallback_text, "schema_valid": value is not None,
                "diagnostics": diagnostics, "attempts": attempts,
                "initial_output_reused": not args.fresh_first_attempts,
                "initial_latency_seconds": initial_latency,
                "additional_latency_seconds": extra_seconds,
                "estimated_chain_latency_seconds": initial_latency + extra_seconds,
                "error": "ALL_EXTRACTION_ATTEMPTS_FAILED" if source == "failed" else None,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            counts[source] += 1
            if source == "failed":
                failures.append(row["resume_id"])
            print(f"sample={index}/{len(prepared)} resume={row['resume_id']} source={source} extra_seconds={extra_seconds:.2f}", flush=True)
            if torch is not None:
                torch.cuda.empty_cache()
    summary = {
        "condition": "v3_complete_chain", "resume_count": len(prepared),
        "source_counts": dict(counts), "failed_resume_ids": failures,
        "seed_jsonl": str(args.seed_jsonl.resolve()),
        "base_model": baseline["base_model"], "adapter_dir": str(args.adapter_dir.resolve()),
        "config": str(args.config.resolve()), "short_prompt": SHORT_PROMPT,
        "text_fallback_prompt": TEXT_PROMPT, "generation": baseline["generation"],
        "physical_gpu": args.device, "gpu_uuid": selected_uuid,
        "uses_gt_json_or_gt_raw_text_as_model_input": False,
        "first_attempts_reused": not args.fresh_first_attempts,
        "ocr_text_fallback_adapter_disabled": True,
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2) if torch else 0,
        "latency_note": "All attempts measured fresh." if args.fresh_first_attempts else "Cached first attempts plus new recovery latency; cached generation limits were not enforced.",
    }
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    with args.output_summary.open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("V3_COMPLETE_EXTRACTION_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
