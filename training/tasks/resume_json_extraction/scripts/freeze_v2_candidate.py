#!/usr/bin/env python3
"""Freeze the selected Resume Schema v2 LoRA candidate with reproducibility hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path("/root/resume")
TASK_ROOT = PROJECT_ROOT / "training/tasks/resume_json_extraction"
DATASET_ROOT = PROJECT_ROOT / "data/synthetic_resume_v2_1000"
DEFAULT_TRAINING_RUN = "extraction_v2_1000_lora_v1_20260826_113258"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise RuntimeError(f"required file is missing: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def selected_metrics(path: Path) -> dict[str, Any]:
    summary = read_json(path)
    return {
        "summary_file": file_record(path),
        "sample_count": summary["sample_count"],
        "json_parse_rate": summary["json_parse_rate"],
        "schema_valid_rate": summary["schema_valid_rate"],
        "complete_success_rate": summary["complete_success_rate"],
        "basics_field_accuracy": summary["basics_field_accuracy"],
        "work_f1": summary["work"]["f1"],
        "education_f1": summary["education"]["f1"],
        "projects_f1": summary["projects"]["f1"],
        "skills_f1": summary["skills"]["f1"],
        "hallucination_rate": summary["hallucination_rate"],
        "truncation_rate": summary["truncation_rate"],
        "repetitive_output_rate": summary["repetitive_output_rate"],
        "failure_counts": summary["failure_counts"],
    }


def atomic_write(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise RuntimeError(f"release manifest already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-id", default="extraction_en_synthetic_v2_candidate")
    parser.add_argument("--training-run", default=DEFAULT_TRAINING_RUN)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "training/releases/resume_json_extraction/extraction_en_synthetic_v2_candidate/manifest.json",
    )
    args = parser.parse_args()

    output_root = TASK_ROOT / "outputs/v2" / args.training_run
    run_root = TASK_ROOT / "runs/v2"
    adapter_dir = output_root / "checkpoint-epoch-2"
    training_report_path = run_root / args.training_run / "report.json"
    training_report = read_json(training_report_path)
    if training_report.get("status") != "succeeded":
        raise RuntimeError("training report is not marked succeeded")

    validation1 = run_root / "v2_lora_epoch1_validation100_v1/summary.json"
    validation2 = run_root / "v2_lora_epoch2_validation100_v1/summary.json"
    test2 = run_root / "v2_lora_epoch2_test100_final_v1/summary.json"
    baseline = run_root / "v2_untrained_validation100_v1/summary.json"

    manifest = {
        "version": 2,
        "release_id": args.release_id,
        "created_at": utc_now(),
        "status": "candidate_frozen",
        "deployment_approved": False,
        "selection": {
            "selected_checkpoint": "epoch-2",
            "selected_using": "fixed_validation_100_before_test_read",
            "test_used_for_selection": False,
            "selection_priority": [
                "schema_valid_rate",
                "complete_success_rate",
                "json_parse_rate",
                "hallucination_rate",
                "field_f1",
            ],
        },
        "scope": {
            "task": "one_complete_english_resume_image_to_resume_v2_json",
            "schema_version": "resume-v2.0",
            "training_language": "english",
            "source_type": "public_synthetic",
            "input_policy": "one_resume_one_image_one_model_call",
            "not_trained_for": ["job_matching", "candidate_scoring", "chinese_ocr"],
        },
        "artifacts": {
            "adapter": {
                "path": str(adapter_dir.resolve()),
                "adapter_config": file_record(adapter_dir / "adapter_config.json"),
                "adapter_weights": file_record(adapter_dir / "adapter_model.safetensors"),
            },
            "base_model_config": file_record(PROJECT_ROOT / "models/deepseek_vl/config.json"),
            "task_config": file_record(TASK_ROOT / "configs/task_v2.yaml"),
            "training_config": file_record(TASK_ROOT / "configs/extraction_v2_1000_lora_v1.yaml"),
            "train_manifest": file_record(TASK_ROOT / "configs/manifests/extraction_v2_1000_train.json"),
            "validation_manifest": file_record(TASK_ROOT / "configs/manifests/extraction_v2_1000_validation.json"),
            "schema": file_record(TASK_ROOT / "schemas/parsed_resume_v2.schema.json"),
            "training_report": file_record(training_report_path),
        },
        "dataset": {
            "root": str(DATASET_ROOT.resolve()),
            "readme": file_record(DATASET_ROOT / "README.md"),
            "validation_report": file_record(DATASET_ROOT / "data/reports/validation_report.json"),
            "train_split": file_record(DATASET_ROOT / "data/splits/train.jsonl"),
            "validation_split": file_record(DATASET_ROOT / "data/splits/validation.jsonl"),
            "test_split": file_record(DATASET_ROOT / "data/splits/test.jsonl"),
            "fixed_counts": {"train": 800, "validation": 100, "test": 100},
        },
        "evaluation": {
            "untrained_validation100": selected_metrics(baseline),
            "epoch1_validation100": selected_metrics(validation1),
            "epoch2_validation100": selected_metrics(validation2),
            "epoch2_test100_final": selected_metrics(test2),
        },
        "known_limitations": [
            "The held-out test set is synthetic English resume data.",
            "Real-world template, scan-quality and domain generalization require separate evaluation.",
            "Three test predictions did not complete the strict end-to-end contract.",
            "The adapter performs extraction only; job matching remains a downstream Qwen/backend task.",
        ],
    }
    output = args.output.expanduser().resolve()
    atomic_write(output, manifest)
    print(f"release_id={args.release_id}")
    print(f"selected_checkpoint={adapter_dir}")
    print(f"output={output}")
    print("V2_EXTRACTION_CANDIDATE_FROZEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
