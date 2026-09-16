#!/usr/bin/env python3
"""Analyze challenge evaluation results by category, layout, degradation, and length."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from metrics_v2 import summarize_records_v2  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def compact(summary: dict[str, Any]) -> dict[str, Any]:
    return {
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
        "latency_seconds_mean": summary["latency_seconds_mean"],
        "failure_counts": summary["failure_counts"],
    }


def atomic_json(path: Path, value: Any) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temp, 0o600)
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target-jsonl", type=Path, required=True)
    parser.add_argument("--reference-summary", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    records = read_jsonl(run_dir / "predictions.jsonl")
    targets = {row["sample_id"]: row for row in read_jsonl(args.target_jsonl.resolve())}
    record_ids = {row["sample_id"] for row in records}
    missing = sorted(record_ids - targets.keys())
    if missing:
        raise RuntimeError(f"missing target metadata for {len(missing)} records")

    groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        key: defaultdict(list)
        for key in ("category", "layout_type", "degradation", "page_count", "image_length_class")
    }
    for record in records:
        metadata = targets[record["sample_id"]].get("metadata") or {}
        values = {
            "category": metadata.get("category", "unknown"),
            "layout_type": metadata.get("layout_type", "unknown"),
            "degradation": (metadata.get("degradation") or {}).get("type", "unknown"),
            "page_count": str(metadata.get("page_count", "unknown")),
            "image_length_class": metadata.get("image_length_class", "unknown"),
        }
        for group_name, value in values.items():
            groups[group_name][str(value)].append(record)

    grouped_metrics = {
        group_name: {
            value: compact(summarize_records_v2(rows))
            for value, rows in sorted(values.items())
        }
        for group_name, values in groups.items()
    }

    failures = []
    for record in records:
        if record.get("error"):
            metadata = targets[record["sample_id"]].get("metadata") or {}
            failures.append(
                {
                    "sample_id": record["sample_id"],
                    "error": record.get("error"),
                    "error_message": record.get("error_message"),
                    "generated_tokens": record.get("generated_tokens"),
                    "truncated": record.get("truncated"),
                    "repetitive_output": record.get("repetitive_output"),
                    "category": metadata.get("category"),
                    "layout_type": metadata.get("layout_type"),
                    "degradation": (metadata.get("degradation") or {}).get("type"),
                    "page_count": metadata.get("page_count"),
                }
            )

    overall = compact(summarize_records_v2(records))
    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_dir": str(run_dir),
        "overall": overall,
        "groups": grouped_metrics,
        "failure_count": len(failures),
        "failure_types": dict(Counter(row["error"] for row in failures)),
        "failures": failures,
    }
    if args.reference_summary:
        reference = json.load(args.reference_summary.resolve().open(encoding="utf-8"))
        reference_compact = compact(reference)
        report["reference"] = reference_compact
        deltas = {}
        for key, challenge_value in overall.items():
            reference_value = reference_compact.get(key)
            if isinstance(challenge_value, (int, float)) and isinstance(reference_value, (int, float)):
                deltas[key] = challenge_value - reference_value
        report["challenge_minus_reference"] = deltas

    output = (args.output or (run_dir / "challenge_analysis.json")).resolve()
    atomic_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"output={output}")
    print("CHALLENGE_ANALYSIS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
