#!/usr/bin/env python3
"""Finalize the frozen V3 candidate with its one-time held-out test report."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from freeze_v3_candidate import (
    DATASET_ROOT,
    PROJECT_ROOT,
    TASK_ROOT,
    atomic_write,
    evaluation_record,
    file_record,
    read_json,
    sha256_file,
    utc_now,
)


CANDIDATE_MANIFEST = (
    PROJECT_ROOT
    / "training/releases/resume_json_extraction/extraction_en_synthetic_v3_candidate/manifest.json"
)
TEST_RUN = "v3_final_epoch2_test300_final_v1"


def verify_candidate(candidate: dict[str, Any]) -> None:
    if candidate.get("status") != "candidate_frozen_before_test":
        raise RuntimeError("candidate manifest has an unexpected status")
    if bool(candidate.get("test_evaluated")):
        raise RuntimeError("candidate manifest unexpectedly claims that test was already evaluated")
    if bool(candidate.get("selection", {}).get("test_used_for_selection")):
        raise RuntimeError("test must not be used for checkpoint selection")

    adapter = candidate["artifacts"]["adapter"]
    for name, record_key in (
        ("adapter_config.json", "adapter_config"),
        ("adapter_model.safetensors", "adapter_weights"),
    ):
        path = Path(adapter[record_key]["path"])
        if sha256_file(path) != adapter[record_key]["sha256"]:
            raise RuntimeError(f"frozen adapter changed after candidate selection: {name}")

    test_split = DATASET_ROOT / "data/splits/test.jsonl"
    recorded_test = candidate["dataset"]["test_split_integrity_only"]
    if sha256_file(test_split) != recorded_test["sha256"]:
        raise RuntimeError("held-out test split changed after candidate freeze")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-id", default="extraction_en_synthetic_v3_final")
    parser.add_argument(
        "--candidate-manifest",
        type=Path,
        default=CANDIDATE_MANIFEST,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "training/releases/resume_json_extraction/extraction_en_synthetic_v3_final/manifest.json"
        ),
    )
    args = parser.parse_args()

    candidate_path = args.candidate_manifest.expanduser().resolve()
    candidate = read_json(candidate_path)
    verify_candidate(candidate)
    test_evaluation = evaluation_record(TEST_RUN)
    structure = test_evaluation["structure"]
    expected_structured = round(float(structure["schema_valid_rate"]) * 300)
    if int(structure["structured_samples_evaluated"]) != expected_structured:
        raise RuntimeError("test semantic coverage is inconsistent with schema coverage")

    manifest = {
        "version": 1,
        "release_id": args.release_id,
        "created_at": utc_now(),
        "status": "final_evaluated",
        "deployment_approved": False,
        "test_evaluated": True,
        "selection": {
            **candidate["selection"],
            "test_used_for_selection": False,
            "candidate_frozen_before_test": True,
        },
        "scope": candidate["scope"],
        "artifacts": candidate["artifacts"],
        "dataset": candidate["dataset"],
        "validation_evaluation": candidate["validation_evaluation"],
        "test_evaluation": test_evaluation,
        "metric_policy": candidate["metric_policy"],
        "provenance": {
            "candidate_manifest": file_record(candidate_path),
            "candidate_release_id": candidate["release_id"],
            "test_run": TEST_RUN,
            "test_run_was_not_used_for_tuning": True,
        },
        "final_result": {
            "sample_count": 300,
            "json_parse_rate": structure["json_parse_rate"],
            "schema_valid_rate": structure["schema_valid_rate"],
            "semantic_coverage_rate": structure["semantic_coverage_rate"],
            "complete_success_rate": test_evaluation["whole_document"]["complete_success_rate"],
            "hallucination_rate": test_evaluation["whole_document"]["hallucination_rate"],
            "truncation_rate": test_evaluation["whole_document"]["truncation_rate"],
            "failure_counts": test_evaluation["whole_document"]["failure_counts"],
        },
        "known_limitations": [
            "Training, validation and held-out test data are synthetic English resumes.",
            "The test schema-valid rate is 93%; failed JSON remains visible in the final metrics.",
            "BERTScore is continuous semantic similarity and has no calibrated correctness threshold.",
            "Long-image inference averages about 46 seconds per resume on the tested V100 GPU.",
            "Chinese OCR and real-world scan generalization are outside this release's evidence.",
            "The adapter performs extraction only; job matching and scoring remain downstream tasks.",
        ],
        "next_stage": {
            "model_changes_allowed": False,
            "allowed_work": [
                "challenge_pressure_test_without_tuning",
                "representative_document_demonstration",
                "backend_adapter_integration",
                "documentation_and_presentation",
            ],
        },
    }
    output = args.output.expanduser().resolve()
    atomic_write(output, manifest)
    print(f"release_id={args.release_id}")
    print(f"selected_checkpoint={candidate['artifacts']['adapter']['path']}")
    print(f"json_parse_rate={manifest['final_result']['json_parse_rate']}")
    print(f"schema_valid_rate={manifest['final_result']['schema_valid_rate']}")
    print(f"output={output}")
    print("V3_EXTRACTION_FINAL_RELEASE_FROZEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
