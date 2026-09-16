#!/usr/bin/env python3
"""Freeze the validation-selected V3 checkpoint before the held-out test is run."""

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
DATASET_ROOT = PROJECT_ROOT / "data/synthetic_resume_v3_3000"
TRAINING_RUN = "extraction_v3_3000_replay_v1_20260830_122017"
VALIDATION_RUNS = {
    "epoch1": "v3_final_epoch1_validation300_v1",
    "epoch2": "v3_final_epoch2_validation300_v1",
}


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
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def evaluation_record(run_name: str) -> dict[str, Any]:
    root = TASK_ROOT / "runs/v3_final" / run_name
    unified_path = root / "unified_evaluation_report.json"
    unified = read_json(unified_path)
    return {
        "unified_report": file_record(unified_path),
        "strict_summary": file_record(root / "summary.json"),
        "semantic_report": file_record(root / "semantic_metrics_bertscore.json"),
        "structure": unified["structure"],
        "basics": unified["basics"],
        "section_item_detection": {
            section: values["item_detection"]
            for section, values in unified["sections"].items()
        },
        "semantic_fields": {
            f"{section}.{field}": {
                "bertscore_f1": metrics.get("bertscore_f1"),
                "sample_count": metrics.get("bertscore_sample_count"),
            }
            for section, values in unified["sections"].items()
            for field, metrics in values["fields"].items()
            if "bertscore_f1" in metrics
        },
        "whole_document": unified["whole_document"],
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-id", default="extraction_en_synthetic_v3_candidate")
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "training/releases/resume_json_extraction/extraction_en_synthetic_v3_candidate/manifest.json"
        ),
    )
    args = parser.parse_args()

    output_root = TASK_ROOT / "outputs/v3_final" / TRAINING_RUN
    run_root = TASK_ROOT / "runs/v3_final"
    adapter_dir = output_root / "checkpoint-epoch-2"
    training_report_path = run_root / TRAINING_RUN / "report.json"
    training_report = read_json(training_report_path)
    if training_report.get("status") != "succeeded":
        raise RuntimeError("training report is not marked succeeded")

    epoch1 = evaluation_record(VALIDATION_RUNS["epoch1"])
    epoch2 = evaluation_record(VALIDATION_RUNS["epoch2"])
    if float(epoch2["structure"]["schema_valid_rate"]) <= float(
        epoch1["structure"]["schema_valid_rate"]
    ):
        raise RuntimeError("epoch-2 does not improve the primary schema-valid selection metric")

    initial_adapter = (
        TASK_ROOT
        / "outputs/v2/extraction_v2_1000_lora_v1_20260826_113258/checkpoint-epoch-2"
    )
    manifest = {
        "version": 1,
        "release_id": args.release_id,
        "created_at": utc_now(),
        "status": "candidate_frozen_before_test",
        "deployment_approved": False,
        "test_evaluated": False,
        "selection": {
            "selected_checkpoint": "epoch-2",
            "selected_using": "fixed_validation_300_with_hybrid_strict_and_bertscore_metrics",
            "test_used_for_selection": False,
            "reason": (
                "Epoch 2 improved JSON/schema and semantic coverage substantially while "
                "retaining approximately 0.99 BERTScore on free-text fields."
            ),
            "selection_priority": [
                "schema_valid_rate",
                "json_parse_rate",
                "semantic_coverage_rate",
                "schema_coverage_adjusted_section_f1",
                "hallucination_truncation_repetition",
                "field_bertscore",
                "complete_exact_success_rate",
            ],
        },
        "scope": {
            "task": "one_complete_english_resume_long_image_to_resume_v2_json",
            "schema_version": "resume-v2.0",
            "training_language": "english",
            "source_type": "public_synthetic",
            "input_policy": "one_resume_one_long_image_one_model_call",
            "not_trained_for": ["job_matching", "candidate_scoring", "chinese_ocr"],
        },
        "artifacts": {
            "adapter": {
                "path": str(adapter_dir.resolve()),
                "adapter_config": file_record(adapter_dir / "adapter_config.json"),
                "adapter_weights": file_record(adapter_dir / "adapter_model.safetensors"),
            },
            "initial_v2_adapter": {
                "path": str(initial_adapter.resolve()),
                "adapter_config": file_record(initial_adapter / "adapter_config.json"),
                "adapter_weights": file_record(initial_adapter / "adapter_model.safetensors"),
            },
            "base_model_config": file_record(PROJECT_ROOT / "models/deepseek_vl/config.json"),
            "dataset_contract_config": file_record(TASK_ROOT / "configs/task_v3_3000_dataset.yaml"),
            "evaluation_config": file_record(TASK_ROOT / "configs/task_v3_3000_final.yaml"),
            "training_config": file_record(TASK_ROOT / "configs/extraction_v3_3000_replay_v1.yaml"),
            "replay_mix_config": file_record(TASK_ROOT / "configs/replay_mix_v3_3000_v1.yaml"),
            "replay_mix_report": file_record(
                TASK_ROOT / "prepared_data/v3_3000_v2_replay_report.json"
            ),
            "mixed_train_data": file_record(
                TASK_ROOT / "prepared_data/v3_3000_v2_replay_train.jsonl"
            ),
            "train_manifest": file_record(
                TASK_ROOT / "configs/manifests/extraction_v3_3000_replay_train.json"
            ),
            "validation_manifest": file_record(
                TASK_ROOT / "configs/manifests/extraction_v3_3000_validation.json"
            ),
            "schema": file_record(TASK_ROOT / "schemas/parsed_resume_v2.schema.json"),
            "training_report": file_record(training_report_path),
        },
        "dataset": {
            "root": str(DATASET_ROOT.resolve()),
            "readme": file_record(DATASET_ROOT / "README.md"),
            "source_validation_report": file_record(
                DATASET_ROOT / "data/reports/validation_report.json"
            ),
            "project_validation_report": file_record(
                TASK_ROOT / "runs/v3_final/dataset_validation_report.json"
            ),
            "train_split": file_record(DATASET_ROOT / "data/splits/train.jsonl"),
            "validation_split": file_record(DATASET_ROOT / "data/splits/validation.jsonl"),
            "test_split_integrity_only": file_record(DATASET_ROOT / "data/splits/test.jsonl"),
            "fixed_counts": {"train": 2400, "validation": 300, "test": 300},
            "training_mix": {"v3_train": 2400, "v2_replay": 500, "total": 2900},
        },
        "validation_evaluation": {"epoch1": epoch1, "epoch2_selected": epoch2},
        "metric_policy": {
            "facts": "normalized_strict_or_date_match",
            "free_text": "bertscore_primary_lexical_auxiliary",
            "bertscore_threshold": "not_calibrated",
            "bertscore_reported_with_coverage": True,
            "single_composite_score": False,
        },
        "known_limitations_before_test": [
            "All training and fixed validation samples are synthetic English resumes.",
            "BERTScore is a continuous similarity measure and has no calibrated correctness threshold.",
            "Long-image inference is relatively slow and reached about 10.4 GB peak GPU memory.",
            "The held-out test set has not been evaluated at candidate-freeze time.",
            "The adapter performs extraction only; job matching remains a downstream task.",
        ],
    }
    output = args.output.expanduser().resolve()
    atomic_write(output, manifest)
    print(f"release_id={args.release_id}")
    print(f"selected_checkpoint={adapter_dir}")
    print(f"output={output}")
    print("V3_EXTRACTION_CANDIDATE_FROZEN_BEFORE_TEST")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
