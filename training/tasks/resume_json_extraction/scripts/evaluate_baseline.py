#!/usr/bin/env python3
"""Run resumable DeepSeek-OCR baseline inference and deterministic metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = TASK_ROOT / "configs" / "task.yaml"
DEFAULT_PROMPT_CONFIG = TASK_ROOT / "configs" / "prompt_experiments.yaml"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from metrics import (  # noqa: E402
    parse_prediction as parse_prediction_v1,
    repetition_stats,
    sample_counts as sample_counts_v1,
    summarize as summarize_v1,
)
from metrics_v2 import (  # noqa: E402
    evaluate_resume_v2,
    normalize_resume_shape_v2,
    parse_prediction_v2,
    repair_incomplete_json_object,
    summarize_records_v2,
)


def first_json_object_complete(text: str) -> bool:
    """Return true once the first JSON object is syntactically complete."""
    start = text.find("{")
    if start < 0:
        return False
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return False
    return isinstance(value, dict)


def safe_cuda_cleanup(torch_module: Any) -> None:
    """Best-effort cleanup after an inference error.

    A malformed visual input can poison a CUDA context with a device-side
    assertion. Cleanup must not hide the original sample-level error or abort
    the resumable evaluator while it is writing its report.
    """
    try:
        torch_module.cuda.empty_cache()
    except Exception as exc:  # pragma: no cover - depends on CUDA runtime
        print(f"cuda_cleanup_skipped={type(exc).__name__}")


def validate_inference_config(inference: dict[str, Any]) -> None:
    """Reject image settings known to violate DeepSeek-OCR's token contract."""
    base_size = int(inference["base_size"])
    image_size = int(inference["image_size"])
    crop_mode = bool(inference["crop_mode"])
    if not crop_mode:
        raise RuntimeError(
            "当前项目绑定的 DeepSeek-OCR 推理实现只验证过 crop_mode=true；"
            "crop_mode=false 会在视觉特征注入阶段触发 Half/Float 类型不一致。"
        )
    if crop_mode and image_size != 640:
        raise RuntimeError(
            "crop_mode=true currently requires image_size=640; the model's "
            "dynamic crop path is hard-coded to produce 100-token patches. "
            "Use crop_mode=false with a supported square size for a high-resolution diagnostic."
        )
    if crop_mode and base_size != 1024:
        raise RuntimeError(
            "crop_mode=true currently requires base_size=1024; other BASE grids "
            "do not match the model's crop token contract."
        )


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise RuntimeError("task config must be an object")
    return value


def load_prompt_profile(path: Path, profile_name: str) -> tuple[str, str]:
    config = load_config(path)
    profiles = config.get("profiles")
    if not isinstance(profiles, dict) or profile_name not in profiles:
        available = ", ".join(sorted(profiles or {})) or "none"
        raise RuntimeError(
            f"unknown prompt profile {profile_name!r}; available profiles: {available}"
        )
    profile = profiles[profile_name]
    if not isinstance(profile, dict):
        raise RuntimeError(f"prompt profile must be an object: {profile_name}")
    prompt = str(profile.get("prompt") or "").strip()
    if not prompt:
        raise RuntimeError(f"prompt profile is empty: {profile_name}")
    return prompt, str(profile.get("description") or "")


def resolve_task_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else TASK_ROOT / path


def load_rows(path: Path, limit: int, offset: int = 0) -> list[dict[str, Any]]:
    rows = []
    seen = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            if seen < offset:
                seen += 1
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"invalid row in {path}")
            rows.append(value)
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def load_sample_ids(path: Path, expected_split: str) -> list[str]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict) or not isinstance(value.get("sample_ids"), list):
        raise RuntimeError(f"sample ID file is invalid: {path}")
    if value.get("split") != expected_split:
        raise RuntimeError(
            f"sample ID split is {value.get('split')!r}, expected {expected_split!r}"
        )
    sample_ids = [str(item) for item in value["sample_ids"]]
    if not sample_ids or len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError("sample IDs must be non-empty and unique")
    return sample_ids


def load_rows_by_ids(path: Path, sample_ids: list[str]) -> list[dict[str, Any]]:
    rows_by_id: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            value = json.loads(line)
            sample_id = str(value.get("sample_id") or "")
            if sample_id in rows_by_id:
                raise RuntimeError(f"duplicate sample in prepared data: {sample_id}")
            rows_by_id[sample_id] = value
    missing = [sample_id for sample_id in sample_ids if sample_id not in rows_by_id]
    if missing:
        raise RuntimeError(f"frozen samples are missing from prepared data: {missing}")
    return [rows_by_id[sample_id] for sample_id in sample_ids]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_frozen_baseline(
    config: dict[str, Any],
    config_path: Path,
    sample_ids_path: Path | None,
    split: str,
    rows: list[dict[str, Any]],
) -> dict[str, str]:
    frozen = config.get("baseline", {}).get("frozen")
    if not isinstance(frozen, dict):
        return {}
    if split != frozen.get("split"):
        raise RuntimeError(
            f"frozen baseline requires split={frozen.get('split')}, received {split}"
        )
    if sample_ids_path is None:
        raise RuntimeError("frozen baseline requires --sample-ids-file")
    expected_count = int(frozen["expected_sample_count"])
    if len(rows) != expected_count:
        raise RuntimeError(f"frozen baseline requires {expected_count} samples, found {len(rows)}")

    model_root = Path(config["baseline"]["base_model"]).resolve()
    artifact_paths = {
        "model_config": model_root / "config.json",
        "model_index": model_root / "model.safetensors.index.json",
        "tokenizer": model_root / "tokenizer.json",
        "schema": resolve_task_path(config["paths"]["schema"]),
    }
    actual_hashes = {name: sha256_file(path) for name, path in artifact_paths.items()}
    expected_hashes = frozen.get("artifact_sha256", {})
    mismatches = {
        name: {"expected": expected_hashes.get(name), "actual": actual}
        for name, actual in actual_hashes.items()
        if expected_hashes.get(name) != actual
    }
    if mismatches:
        raise RuntimeError(f"frozen baseline artifact mismatch: {mismatches}")
    return {
        "config_sha256": sha256_file(config_path),
        "sample_ids_sha256": sha256_file(sample_ids_path),
        **{f"{name}_sha256": value for name, value in actual_hashes.items()},
    }


def load_existing(path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    if not path.is_file():
        return [], set()
    records = []
    completed = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            records.append(record)
            completed.add(record["sample_id"])
    return records, completed


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def install_generation_guard(
    model: Any,
    tokenizer: Any,
    generation: dict[str, Any],
    torch: Any,
) -> dict[str, Any]:
    """Temporarily constrain the model's hard-coded generation call."""
    original_generate = model.generate
    trace: dict[str, Any] = {}

    def guarded_generate(*args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            raise RuntimeError("generation guard did not receive input_ids")

        input_tokens = int(input_ids.shape[-1])
        max_context_tokens = int(
            generation.get("max_context_tokens")
            or getattr(model.config, "max_position_embeddings", 8192)
        )
        configured_max_new_tokens = int(generation["max_new_tokens"])
        available_tokens = max_context_tokens - input_tokens
        if available_tokens <= 0:
            raise RuntimeError(
                f"input has {input_tokens} tokens, exceeding context limit {max_context_tokens}"
            )
        effective_max_new_tokens = min(configured_max_new_tokens, available_tokens)
        eos_token_id = tokenizer.eos_token_id
        if eos_token_id is None:
            eos_token_id = int(generation.get("eos_token_id", 1))
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = int(generation.get("pad_token_id", eos_token_id))

        kwargs["max_new_tokens"] = effective_max_new_tokens
        kwargs["attention_mask"] = torch.ones_like(input_ids, dtype=torch.long)
        kwargs["eos_token_id"] = eos_token_id
        kwargs["pad_token_id"] = pad_token_id
        kwargs["do_sample"] = bool(generation.get("do_sample", False))
        kwargs["no_repeat_ngram_size"] = int(generation.get("no_repeat_ngram_size", 0))
        json_completion_guard = bool(generation.get("json_completion_guard", False))
        if json_completion_guard:
            from transformers import LogitsProcessorList

            class JsonCompletionEosGuard:
                """Suppress EOS until the generated text contains one complete JSON object."""

                def __init__(self, prefix_tokens: int) -> None:
                    self.prefix_tokens = prefix_tokens

                def __call__(self, token_ids: Any, scores: Any) -> Any:
                    generated = token_ids[0, self.prefix_tokens :]
                    text = tokenizer.decode(generated, skip_special_tokens=True)
                    if not first_json_object_complete(text):
                        scores[:, int(eos_token_id)] = torch.finfo(scores.dtype).min
                    return scores

            existing_processors = list(kwargs.get("logits_processor") or [])
            existing_processors.append(JsonCompletionEosGuard(input_tokens))
            kwargs["logits_processor"] = LogitsProcessorList(existing_processors)
        if not kwargs["do_sample"]:
            kwargs.pop("temperature", None)
            kwargs.pop("top_p", None)
            kwargs.pop("top_k", None)

        output = original_generate(*args, **kwargs)
        sequences = output.sequences if hasattr(output, "sequences") else output
        generated_tokens = int(sequences.shape[-1]) - input_tokens
        ended_with_eos = bool(
            generated_tokens > 0 and int(sequences[0, -1].item()) == eos_token_id
        )
        limit_reached = generated_tokens >= effective_max_new_tokens and not ended_with_eos
        generated_text = tokenizer.decode(
            sequences[0, input_tokens:], skip_special_tokens=True
        )
        trace.clear()
        trace.update(
            {
                "input_tokens": input_tokens,
                "max_context_tokens": max_context_tokens,
                "configured_max_new_tokens": configured_max_new_tokens,
                "effective_max_new_tokens": effective_max_new_tokens,
                "generated_tokens": generated_tokens,
                "ended_with_eos": ended_with_eos,
                "limit_reached": limit_reached,
                "json_completion_guard": json_completion_guard,
                "json_complete_at_end": first_json_object_complete(generated_text),
                "stop_reason": (
                    "eos" if ended_with_eos else "max_new_tokens" if limit_reached else "other"
                ),
            }
        )
        return output

    model.generate = guarded_generate
    return trace


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "challenge"),
        default="validation",
    )
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--run-name", default="baseline_smoke")
    parser.add_argument(
        "--sample-ids-file",
        type=Path,
        default=None,
        help="Use this ordered, fixed sample ID manifest instead of the first --limit rows",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Optional PEFT adapter to evaluate on top of the base model",
    )
    parser.add_argument(
        "--prompt-override",
        default="",
        help="Diagnostic only: replace the task prompt without changing task.yaml",
    )
    parser.add_argument(
        "--prompt-profile",
        default="",
        help="Evaluate a named structured-JSON prompt instead of treating it as diagnostic",
    )
    parser.add_argument(
        "--prompt-config",
        type=Path,
        default=DEFAULT_PROMPT_CONFIG,
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or positive")
    if args.offset < 0:
        parser.error("--offset must be zero or positive")
    if re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name) is None:
        parser.error("--run-name may contain only letters, digits, underscore, and hyphen")

    config_path = args.config.resolve()
    config = load_config(config_path)
    baseline = config["baseline"]
    metrics_version = str(baseline.get("metrics_version", "v1"))
    if metrics_version not in {"v1", "v2"}:
        raise RuntimeError(f"unsupported baseline metrics_version: {metrics_version}")
    inference = baseline["inference"]
    generation = baseline["generation"]
    validate_inference_config(inference)
    if args.prompt_override.strip() and args.prompt_profile.strip():
        parser.error("--prompt-override and --prompt-profile cannot be used together")
    prompt_profile = args.prompt_profile.strip()
    prompt_description = ""
    if prompt_profile:
        evaluation_prompt, prompt_description = load_prompt_profile(
            args.prompt_config.resolve(),
            prompt_profile,
        )
    else:
        evaluation_prompt = args.prompt_override.strip() or str(config["prompt"]).strip()
    diagnostic_prompt = bool(args.prompt_override.strip())
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    physical_device = torch.cuda.get_device_name(0)
    model_path = Path(baseline["base_model"]).resolve()
    adapter_dir = args.adapter_dir.resolve() if args.adapter_dir else None
    adapter_hashes: dict[str, str] = {}
    if adapter_dir:
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            adapter_file = adapter_dir / filename
            if not adapter_file.is_file():
                raise RuntimeError(f"adapter file is missing: {adapter_file}")
            adapter_hashes[filename] = sha256_file(adapter_file)
    dataset_root = Path(config["paths"]["dataset_root"]).resolve()
    prepared_dir = resolve_task_path(config["paths"]["prepared_data_dir"])
    input_path = prepared_dir / f"{args.split}.jsonl"
    sample_ids_path = args.sample_ids_file.resolve() if args.sample_ids_file else None
    if sample_ids_path:
        rows = load_rows_by_ids(input_path, load_sample_ids(sample_ids_path, args.split))
    else:
        rows = load_rows(input_path, args.limit, args.offset)
    frozen_hashes = validate_frozen_baseline(
        config,
        config_path,
        sample_ids_path,
        args.split,
        rows,
    )
    run_dir = resolve_task_path(config["paths"]["runs_dir"]) / args.run_name
    predictions_path = run_dir / "predictions.jsonl"
    summary_path = run_dir / "summary.json"
    manifest_path = run_dir / "run_manifest.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)

    if args.force and predictions_path.exists():
        predictions_path.unlink()
    existing_records, completed_ids = load_existing(predictions_path)
    pending_rows = [row for row in rows if row["sample_id"] not in completed_ids]

    manifest = {
        "task_id": config["task"]["id"],
        "config": str(config_path),
        "frozen_baseline_version": baseline.get("frozen", {}).get("version"),
        "artifact_sha256": frozen_hashes,
        "sample_ids_file": str(sample_ids_path) if sample_ids_path else None,
        "run_name": args.run_name,
        "started_at": utc_now(),
        "split": args.split,
        "limit": len(rows) if sample_ids_path else args.limit,
        "offset": args.offset,
        "requested_samples": len(rows),
        "already_completed": len(existing_records),
        "base_model": str(model_path),
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_sha256": adapter_hashes,
        "physical_gpu": args.device,
        "gpu_name": physical_device,
        "inference": inference,
        "generation": generation,
        "prompt": evaluation_prompt,
        "prompt_profile": prompt_profile or None,
        "prompt_description": prompt_description or None,
        "diagnostic_prompt_override": diagnostic_prompt,
        "status": "running",
    }
    write_json(manifest_path, manifest)

    if pending_rows:
        attention = str(inference["attention_implementation"])
        dtype_name = str(inference["dtype"])
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype_name)
        if dtype is None:
            raise RuntimeError(f"unsupported dtype: {dtype_name}")
        print(f"loading_model={model_path} gpu={args.device} attention={attention} dtype={dtype_name}")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        base_model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=dtype,
            _attn_implementation=attention,
        ).eval().cuda()
        adapter_holder = None
        if adapter_dir:
            from peft import PeftModel

            adapter_holder = PeftModel.from_pretrained(
                base_model,
                adapter_dir,
                is_trainable=False,
            ).eval()
            model = adapter_holder.get_base_model().eval()
            print(f"loaded_adapter={adapter_dir}")
        else:
            model = base_model
        generation_trace = install_generation_guard(model, tokenizer, generation, torch)
        torch.cuda.reset_peak_memory_stats()

        for index, row in enumerate(pending_rows, start=1):
            image_path = (dataset_root / row["image"]).resolve()
            prompt = f"<image>\n{evaluation_prompt}"
            started = time.perf_counter()
            raw_output = ""
            error = None
            error_message = None
            error_traceback = None
            generation_trace.clear()
            try:
                raw_output = model.infer(
                    tokenizer,
                    prompt=prompt,
                    image_file=str(image_path),
                    output_path=str(run_dir / "model_scratch"),
                    base_size=int(inference["base_size"]),
                    image_size=int(inference["image_size"]),
                    crop_mode=bool(inference["crop_mode"]),
                    save_results=False,
                    test_compress=False,
                    eval_mode=True,
                )
                if not isinstance(raw_output, str):
                    raw_output = str(raw_output or "")
            except Exception as exception:
                error = f"INFERENCE_{type(exception).__name__}"
                error_message = str(exception)[:2000]
                error_traceback = traceback.format_exc(limit=8)[-8000:]
            latency = time.perf_counter() - started
            parsed = (
                parse_prediction_v2(raw_output)
                if metrics_version == "v2"
                else parse_prediction_v1(raw_output)
            )
            if error is None:
                error = parsed.error
            safe_value = None
            safe_actions: dict[str, int] = {}
            json_suffix = ""
            safe_source = parsed.value
            if (
                metrics_version == "v2"
                and safe_source is None
                and bool(generation.get("json_suffix_repair", False))
            ):
                safe_source, json_suffix = repair_incomplete_json_object(raw_output)
            if metrics_version == "v2" and safe_source is not None:
                safe_value, safe_actions = normalize_resume_shape_v2(safe_source)
            safe_schema_valid = bool(safe_value is not None)
            counts = (
                (
                    evaluate_resume_v2(parsed.value, row["target"])
                    if metrics_version == "v2"
                    else sample_counts_v1(parsed.value, row["target"])
                )
                if not diagnostic_prompt
                and parsed.schema_valid
                and parsed.value is not None
                else None
            )
            safe_counts = (
                evaluate_resume_v2(safe_value, row["target"])
                if metrics_version == "v2"
                and not diagnostic_prompt
                and safe_value is not None
                else None
            )
            output_tokens = len(
                tokenizer.encode(raw_output, add_special_tokens=False)
            ) if raw_output else 0
            repetition = repetition_stats(raw_output)
            truncated = bool(generation_trace.get("limit_reached"))
            record = {
                "sample_id": row["sample_id"],
                "resume_id": row["resume_id"],
                "split": args.split,
                "image": row["image"],
                "raw_output": raw_output,
                "parsed_output": parsed.value,
                "json_parse_ok": parsed.json_parse_ok,
                "schema_valid": parsed.schema_valid,
                "safe_parsed_output": safe_value,
                "safe_schema_valid": safe_schema_valid,
                "safe_normalization_actions": safe_actions,
                "json_suffix_repair_applied": bool(json_suffix),
                "json_suffix_repair_length": len(json_suffix),
                "error": error,
                "error_message": error_message,
                "error_traceback": error_traceback,
                "diagnostic_prompt_override": diagnostic_prompt,
                "prompt_profile": prompt_profile or None,
                "counts": counts,
                "safe_counts": safe_counts,
                "output_tokens": output_tokens,
                "input_tokens": generation_trace.get("input_tokens"),
                "generated_tokens": generation_trace.get("generated_tokens"),
                "effective_max_new_tokens": generation_trace.get("effective_max_new_tokens"),
                "generation_stop_reason": generation_trace.get("stop_reason"),
                "ended_with_eos": generation_trace.get("ended_with_eos"),
                "json_completion_guard": generation_trace.get("json_completion_guard"),
                "json_complete_at_end": generation_trace.get("json_complete_at_end"),
                "truncated": truncated,
                "repetition": repetition,
                "repetitive_output": repetition["repetitive"],
                "latency_seconds": round(latency, 6),
                "peak_gpu_memory_mb": round(
                    torch.cuda.max_memory_allocated() / 1024 / 1024, 2
                ),
                "finished_at": utc_now(),
            }
            append_record(predictions_path, record)
            existing_records.append(record)
            print(
                f"sample={index}/{len(pending_rows)} id={row['sample_id']} "
                f"json={parsed.json_parse_ok} schema={parsed.schema_valid} "
                f"tokens={output_tokens} stop={generation_trace.get('stop_reason') or 'unknown'} "
                f"repeat={repetition['repeat_ratio']:.3f} seconds={latency:.2f} "
                f"error={error or 'none'}"
            )
            safe_cuda_cleanup(torch)

        del model, base_model, adapter_holder, tokenizer
        safe_cuda_cleanup(torch)

    summary = (
        summarize_records_v2(existing_records)
        if metrics_version == "v2"
        else summarize_v1(existing_records)
    )
    summary.update(
        {
            "task_id": config["task"]["id"],
            "run_name": args.run_name,
            "split": args.split,
            "base_model": str(model_path),
            "adapter_dir": str(adapter_dir) if adapter_dir else None,
            "diagnostic_prompt_override": diagnostic_prompt,
            "prompt_profile": prompt_profile or None,
            "finished_at": utc_now(),
        }
    )
    write_json(summary_path, summary)
    manifest["status"] = "completed"
    manifest["finished_at"] = summary["finished_at"]
    manifest["completed_samples"] = len(existing_records)
    write_json(manifest_path, manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"run_dir={run_dir}")
    inference_failures = sum(
        str(record.get("error") or "").startswith("INFERENCE_")
        for record in existing_records
    )
    if existing_records and inference_failures == len(existing_records):
        print("BASELINE_INFERENCE_FAILED")
        return 2
    if diagnostic_prompt:
        print("DIAGNOSTIC_INFERENCE_OK")
        return 0
    print("BASELINE_EVALUATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
