#!/usr/bin/env python3
"""Summarize field-level content mismatches from a saved evaluation run.

The evaluator already stores per-field counts in each prediction record. This
script reads those records only; it never runs inference or changes data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any, force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"output exists; pass --force: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp, 0o600)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target-jsonl", type=Path, help="Optional split JSONL for exact field comparison")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    predictions = run_dir / "predictions.jsonl"
    rows = [json.loads(line) for line in predictions.open(encoding="utf-8") if line.strip()]
    targets: dict[str, Any] = {}
    if args.target_jsonl:
        targets = {
            row["sample_id"]: row.get("target")
            for row in (json.loads(line) for line in args.target_jsonl.open(encoding="utf-8") if line.strip())
        }
    field_error_units: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []
    strict_failures = 0

    for row in rows:
        if not row.get("schema_valid"):
            strict_failures += 1
        counts = row.get("counts") or {}
        sample_fields: set[str] = set()
        for section, section_counts in counts.items():
            if not isinstance(section_counts, dict):
                continue
            for field, metric in (section_counts.get("fields") or {}).items():
                if not isinstance(metric, dict):
                    continue
                mismatch = False
                if "correct" in metric and "gold_total" in metric:
                    mismatch = metric.get("correct", 0) < metric.get("gold_total", 0)
                    if mismatch:
                        field_error_units[f"{section}.{field}"] += (
                            metric.get("gold_total", 0) - metric.get("correct", 0)
                        )
                elif "f1" in metric:
                    mismatch = metric.get("f1", 1) < 1
                    if mismatch:
                        field_error_units[f"{section}.{field}"] += 1
                if mismatch:
                    sample_fields.add(f"{section}.{field}")
        exact_mismatch_paths: list[str] = []
        target = targets.get(row.get("sample_id"))
        predicted = row.get("parsed_output")

        def compare(left: Any, right: Any, path: str) -> None:
            if isinstance(left, dict) and isinstance(right, dict):
                for key in sorted(set(left) | set(right)):
                    if key not in left or key not in right:
                        exact_mismatch_paths.append(f"{path}.{key}")
                    else:
                        compare(left[key], right[key], f"{path}.{key}")
            elif isinstance(left, list) and isinstance(right, list):
                for index in range(max(len(left), len(right))):
                    if index >= len(left) or index >= len(right):
                        exact_mismatch_paths.append(f"{path}[{index}]")
                    else:
                        compare(left[index], right[index], f"{path}[{index}]")
            elif left != right:
                exact_mismatch_paths.append(path)

        if row.get("schema_valid") and isinstance(predicted, dict) and isinstance(target, dict):
            if (counts.get("complete_exact_success") is False) or not counts:
                compare(predicted, target, "$")
                sample_fields.update(exact_mismatch_paths)
        if sample_fields or not row.get("schema_valid"):
            samples.append(
                {
                    "sample_id": row.get("sample_id"),
                    "error": row.get("error"),
                    "schema_valid": bool(row.get("schema_valid")),
                    "json_parse_ok": bool(row.get("json_parse_ok")),
                    "truncated": bool(row.get("truncated")),
                    "fields": sorted(sample_fields),
                    "exact_mismatch_paths": exact_mismatch_paths,
                }
            )

    report = {
        "version": 1,
        "created_at": utc_now(),
        "run_dir": str(run_dir),
        "predictions_sha256": sha256_file(predictions),
        "sample_count": len(rows),
        "strict_failure_count": strict_failures,
        "field_error_units": dict(sorted(field_error_units.items(), key=lambda item: (-item[1], item[0]))),
        "exact_mismatch_field_paths": dict(Counter(
            path for sample in samples for path in sample["exact_mismatch_paths"]
        )),
        "samples_with_content_or_schema_issue": len(samples),
        "samples": samples,
        "notes": [
            "field_error_units are derived from evaluator counts; they are not semantic scores",
            "strict failures are reported separately by diagnose_schema_failures.py",
        ],
    }
    write_json(args.output.resolve(), report, args.force)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"output={args.output.resolve()}")
    print("TEST_CONTENT_DIAGNOSIS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
