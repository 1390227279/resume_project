#!/usr/bin/env python3
"""Create a hash-pinned manifest for the current extraction baseline candidate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from evaluate_baseline import sha256_file, utc_now


TASK_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = TASK_ROOT.parents[2]
DEFAULT_ADAPTER = (
    TASK_ROOT
    / "outputs"
    / "extraction2659_long_v1_20260816_015433"
    / "checkpoint-epoch-2"
)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def file_record(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise RuntimeError(f"file is missing: {resolved}")
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def adapter_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    files = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        files[name] = file_record(resolved / name)
    return {"path": str(resolved), "files": files}


def safe_metrics(run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir.resolve() / "summary_safe_normalization.json"
    summary = read_json(summary_path)
    safe = summary["safe_normalization"]
    return {
        "run_dir": str(run_dir.resolve()),
        "summary_file": file_record(summary_path),
        "sample_count": summary["sample_count"],
        "strict": {
            "json_parse_rate": summary["json_parse_rate"],
            "schema_valid_rate": summary["schema_valid_rate"],
            "complete_success_rate": summary["complete_success_rate"],
            "truncation_rate": summary["truncation_rate"],
        },
        "safe": safe["metrics"],
        "unparseable_sample_count": safe["unparseable_sample_count"],
        "recovered_schema_sample_count": safe["recovered_schema_sample_count"],
    }


def write_json_atomic(path: Path, value: Any) -> None:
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
    parser.add_argument("--release-id", default="extraction_en_synthetic_v1_candidate")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "training"
        / "releases"
        / "resume_json_extraction"
        / "extraction_en_synthetic_v1_candidate"
        / "manifest.json",
    )
    args = parser.parse_args()
    core_run = TASK_ROOT / "runs" / "extraction2659_long_epoch2_validation60_v1"
    long_run = TASK_ROOT / "runs" / "extraction2659_long_epoch2_validation_long24_v1"
    real_report_path = TASK_ROOT / "runs" / "real_pdf_fc77314d_adapter_v1_candidate.json"
    real_report = read_json(real_report_path)
    manifest = {
        "version": 1,
        "release_id": args.release_id,
        "created_at": utc_now(),
        "status": "baseline_candidate_frozen",
        "deployment_approved": False,
        "scope": {
            "task": "resume_page_image_to_parsed_resume_v1_json",
            "training_language": "english",
            "data_domain": "public_synthetic_single_image_resume",
            "known_out_of_domain": ["chinese_resume", "multi_page_continuation"],
        },
        "artifacts": {
            "adapter": adapter_record(args.adapter_dir),
            "training_config": file_record(
                TASK_ROOT / "configs" / "extraction2659_long_v1.yaml"
            ),
            "training_manifest": file_record(
                TASK_ROOT / "configs" / "extraction2659_long_samples_v1.json"
            ),
            "schema": file_record(
                TASK_ROOT / "schemas" / "parsed_resume.schema.json"
            ),
            "prompt_config": file_record(
                TASK_ROOT / "configs" / "prompt_experiments.yaml"
            ),
        },
        "prompt_profile": "json_simple",
        "evaluation": {
            "held_out_test_read": False,
            "core_validation60": safe_metrics(core_run),
            "long_validation24": safe_metrics(long_run),
            "real_pdf_smoke": {
                "report_sha256": sha256_file(real_report_path),
                "summary": real_report["summary"],
                "content_copied_into_release": False,
            },
        },
        "known_limitations": [
            "No Chinese targets exist in the prepared train or validation split.",
            "Training samples contain one complete resume image rather than page-level continuation images.",
            "ParsedResume v1 has no projects field.",
            "A real Chinese two-page PDF produced cross-page identity hallucination and section misclassification.",
        ],
        "next_contract": "ParsedResume v2 with projects and page-visible-facts-only policy",
    }
    output = args.output.expanduser().resolve()
    if output.exists():
        raise RuntimeError(f"release manifest already exists: {output}")
    write_json_atomic(output, manifest)
    print(f"release_id={args.release_id}")
    print(f"deployment_approved={manifest['deployment_approved']}")
    print(f"output={output}")
    print("EXTRACTION_CANDIDATE_FROZEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
