#!/usr/bin/env python3
"""Compare saved evaluation summaries without running inference."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


METRICS = (
    ("json_parse_rate", "json_parse_rate"),
    ("schema_valid_rate", "schema_valid_rate"),
    ("complete_success_rate", "complete_success_rate"),
    ("basics_field_accuracy", "basics_field_accuracy"),
    ("work_f1", "work.f1"),
    ("education_f1", "education.f1"),
    ("projects_f1", "projects.f1"),
    ("skills_f1", "skills.f1"),
    ("hallucination_rate", "hallucination_rate"),
    ("truncation_rate", "truncation_rate"),
    ("repetitive_output_rate", "repetitive_output_rate"),
    ("latency_seconds_mean", "latency_seconds_mean"),
    ("peak_gpu_memory_mb", "peak_gpu_memory_mb"),
)


def get_path(value: dict[str, Any], path: str) -> Any:
    current: Any = value
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    parser.add_argument("--run", type=Path, action="append", nargs=2, metavar=("LABEL", "SUMMARY"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [(label, json.load(path.resolve().open(encoding="utf-8"))) for label, path in args.run]
    rows = []
    for label, report in reports:
        row = {"label": label, "run_name": report.get("run_name"), "sample_count": report.get("sample_count")}
        for output_key, path in METRICS:
            row[output_key] = get_path(report, path)
        rows.append(row)
    deltas = []
    if len(rows) >= 2:
        base, candidate = rows[0], rows[1]
        for output_key, _ in METRICS:
            left, right = base.get(output_key), candidate.get(output_key)
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                deltas.append({"metric": output_key, "base": left, "candidate": right, "candidate_minus_base": right - left})
    result = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "runs": rows,
        "deltas_first_to_second": deltas,
        "notes": [
            "This compares saved summaries only; it never runs inference.",
            "Conditional field metrics must be read together with schema_valid_rate.",
            "Use a new untouched test split for final model selection after configuration experiments.",
        ],
    }
    output = args.output.resolve()
    atomic_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"output={output}")
    print("EVALUATION_COMPARISON_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
