#!/usr/bin/env python3
"""Recompute deterministic metrics from an existing run without loading a model."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from metrics import (
    SAFE_NORMALIZATION_VERSION,
    normalize_parsed_resume,
    parse_prediction,
    sample_counts,
    summarize,
)


TASK_ROOT = Path(__file__).resolve().parents[1]
STRICT_SUMMARY_KEYS = (
    "sample_count",
    "json_parse_rate",
    "schema_valid_rate",
    "basics_field_accuracy",
    "work",
    "education",
    "skills",
    "hallucination_rate",
    "structured_samples_evaluated",
    "complete_success_rate",
    "empty_output_rate",
    "truncation_rate",
    "repetitive_output_rate",
    "failure_counts",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"invalid object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_json(path: Path, value: Any, force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"output already exists; pass --force to replace it: {path}")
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute strict and field-level metrics from saved predictions."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--prepared-data-dir", type=Path, default=TASK_ROOT / "prepared_data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-metric-correction",
        action="store_true",
        help="Write an intentional metric-semantic correction and record the drift.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    predictions_path = run_dir / "predictions.jsonl"
    old_summary_path = run_dir / "summary.json"
    prepared_path = args.prepared_data_dir.resolve() / f"{args.split}.jsonl"
    output_path = (args.output or (run_dir / "summary_field_diagnostics.json")).resolve()

    predictions = read_jsonl(predictions_path)
    gold_rows = read_jsonl(prepared_path)
    gold_by_id = {str(row.get("sample_id")): row for row in gold_rows}
    if len(gold_by_id) != len(gold_rows):
        raise RuntimeError(f"duplicate sample IDs in {prepared_path}")

    seen = set()
    recalculated = []
    normalized_records = []
    normalization_actions: Counter = Counter()
    normalization_applied_count = 0
    recovered_schema_count = 0
    for record in predictions:
        sample_id = str(record.get("sample_id") or "")
        if not sample_id or sample_id in seen:
            raise RuntimeError(f"missing or duplicate prediction sample ID: {sample_id!r}")
        seen.add(sample_id)
        row = gold_by_id.get(sample_id)
        if row is None:
            raise RuntimeError(f"prediction sample is absent from {prepared_path}: {sample_id}")
        if str(record.get("split")) != args.split:
            raise RuntimeError(
                f"prediction split mismatch for {sample_id}: {record.get('split')!r}"
            )

        updated = dict(record)
        parsed = parse_prediction(str(record.get("raw_output") or ""))
        updated["json_parse_ok"] = parsed.json_parse_ok
        updated["schema_valid"] = parsed.schema_valid
        updated["parsed_output"] = parsed.value
        if not str(record.get("error") or "").startswith("INFERENCE_"):
            updated["error"] = parsed.error
        updated["counts"] = (
            sample_counts(parsed.value, row["target"])
            if parsed.schema_valid and parsed.value is not None
            else None
        )
        recalculated.append(updated)

        normalized = normalize_parsed_resume(parsed.value)
        normalized_valid = normalized.value is not None
        normalized_record = dict(updated)
        normalized_record["schema_valid"] = normalized_valid
        normalized_record["parsed_output"] = normalized.value
        normalized_record["counts"] = (
            sample_counts(normalized.value, row["target"])
            if normalized.value is not None
            else None
        )
        if normalized_valid and not parsed.schema_valid:
            recovered_schema_count += 1
        if normalized.actions:
            normalization_applied_count += 1
            normalization_actions.update(normalized.actions)
        normalized_records.append(normalized_record)

    summary = summarize(recalculated)
    normalized_summary = summarize(normalized_records)
    old_summary = read_json(old_summary_path) if old_summary_path.is_file() else {}
    drift = {
        key: {"old": old_summary.get(key), "recalculated": summary.get(key)}
        for key in STRICT_SUMMARY_KEYS
        if key in old_summary and old_summary.get(key) != summary.get(key)
    }
    if drift and not args.allow_metric_correction:
        raise RuntimeError(f"strict metric drift detected; refusing output: {drift}")

    for key in (
        "task_id",
        "run_name",
        "split",
        "base_model",
        "adapter_dir",
        "diagnostic_prompt_override",
        "prompt_profile",
        "finished_at",
    ):
        if key in old_summary:
            summary[key] = old_summary[key]
    summary["reanalyzed_at"] = utc_now()
    summary["reanalyzed_from"] = str(predictions_path)
    summary["strict_metrics_unchanged"] = not bool(drift)
    summary["metric_correction_applied"] = bool(drift)
    summary["metric_drift"] = drift
    summary["safe_normalization"] = {
        "version": SAFE_NORMALIZATION_VERSION,
        "scope": "already_parseable_json_only",
        "repairs_invalid_json": False,
        "parseable_sample_count": sum(
            bool(record.get("json_parse_ok")) for record in recalculated
        ),
        "unparseable_sample_count": sum(
            not bool(record.get("json_parse_ok")) for record in recalculated
        ),
        "normalization_applied_sample_count": normalization_applied_count,
        "recovered_schema_sample_count": recovered_schema_count,
        "action_counts": dict(sorted(normalization_actions.items())),
        "metrics": {
            key: normalized_summary[key]
            for key in (
                "json_parse_rate",
                "schema_valid_rate",
                "basics_field_accuracy",
                "work",
                "education",
                "skills",
                "hallucination_rate",
                "structured_samples_evaluated",
                "complete_success_rate",
            )
        },
    }
    write_json(output_path, summary, args.force)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"output={output_path}")
    print("RUN_REANALYSIS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
