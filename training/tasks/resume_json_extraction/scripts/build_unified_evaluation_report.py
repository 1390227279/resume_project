#!/usr/bin/env python3
"""Combine strict resume metrics and BERTScore into one auditable report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SECTIONS = ("work", "education", "projects", "skills")
SEMANTIC_FIELDS = {
    "work.position",
    "work.summary",
    "education.area",
    "education.studyType",
    "projects.description",
}
FIELD_POLICIES = {
    "work.name": "normalized_strict_match",
    "work.position": "normalized_strict_match_plus_bertscore",
    "work.startDate": "normalized_date_match",
    "work.endDate": "normalized_date_match",
    "work.summary": "bertscore_primary_lexical_auxiliary",
    "education.institution": "normalized_strict_match",
    "education.area": "normalized_strict_match_plus_bertscore",
    "education.studyType": "normalized_strict_match_plus_bertscore",
    "education.startDate": "normalized_date_match",
    "education.endDate": "normalized_date_match",
    "projects.name": "normalized_strict_match",
    "projects.description": "bertscore_primary_lexical_auxiliary",
    "projects.startDate": "normalized_date_match",
    "projects.endDate": "normalized_date_match",
    "projects.keywords": "normalized_set_precision_recall_f1",
    "skills.name": "normalized_strict_match",
    "skills.keywords": "normalized_set_precision_recall_f1",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, value: Any, force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"output exists; pass --force: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _same_rate(left: Any, right: Any) -> bool:
    return abs(float(left) - float(right)) <= 1e-12


def build_unified_report(
    strict: dict[str, Any],
    semantic: dict[str, Any],
    *,
    candidate_id: str,
    split: str,
) -> dict[str, Any]:
    sample_count = int(strict["sample_count"])
    if int(semantic["sample_count"]) != sample_count:
        raise RuntimeError("strict and semantic reports have different sample counts")
    for name in ("json_parse_rate", "schema_valid_rate"):
        if not _same_rate(strict[name], semantic[name]):
            raise RuntimeError(f"strict and semantic reports disagree on {name}")
    semantic_metric = semantic.get("semantic_metric") or {}
    if not bool(semantic_metric.get("available")):
        raise RuntimeError("semantic metric is unavailable")

    schema_coverage = float(strict["schema_valid_rate"])
    semantic_means = semantic.get("semantic_means") or {}
    semantic_counts = semantic.get("semantic_sample_counts") or {}
    sections: dict[str, Any] = {}
    for section in SECTIONS:
        source = strict[section]
        fields = {}
        for field, field_metrics in source.get("fields", {}).items():
            key = f"{section}.{field}"
            value = {
                "policy": FIELD_POLICIES[key],
                "strict_or_lexical_metrics": field_metrics,
            }
            if key in SEMANTIC_FIELDS:
                value["bertscore_f1"] = semantic_means.get(key)
                value["bertscore_sample_count"] = int(semantic_counts.get(key, 0))
            fields[field] = value
        sections[section] = {
            "item_detection": {
                "precision": source["precision"],
                "recall": source["recall"],
                "conditional_f1": source["f1"],
                "schema_coverage_adjusted_f1": float(source["f1"]) * schema_coverage,
                "matched_items": source.get("matched_items"),
                "predicted_items": source.get("predicted_items"),
                "gold_items": source.get("gold_items"),
            },
            "fields": fields,
        }

    return {
        "version": 1,
        "created_at": utc_now(),
        "candidate_id": candidate_id,
        "split": split,
        "sample_count": sample_count,
        "metric_policy": {
            "structure": "json_parse_rate_and_schema_valid_rate",
            "repeated_sections": "one_to_one_item_alignment_precision_recall_f1",
            "facts": "normalized_strict_or_date_match",
            "free_text": "bertscore_primary_with_lexical_auxiliary",
            "keywords": "normalized_set_precision_recall_f1",
            "whole_document": "exact_success_and_operational_failure_rates",
            "single_composite_score": False,
        },
        "structure": {
            "json_parse_rate": strict["json_parse_rate"],
            "schema_valid_rate": strict["schema_valid_rate"],
            "semantic_coverage_rate": semantic["semantic_coverage_rate"],
            "structured_samples_evaluated": semantic["structured_samples_evaluated"],
            "skipped_semantic_samples": len(semantic.get("skipped_samples") or []),
        },
        "basics": {
            "policy": "normalized_strict_match",
            "conditional_field_accuracy": strict["basics_field_accuracy"],
            "schema_coverage_adjusted_field_accuracy": (
                float(strict["basics_field_accuracy"]) * schema_coverage
            ),
        },
        "sections": sections,
        "whole_document": {
            "complete_success_rate": strict["complete_success_rate"],
            "hallucination_rate": strict["hallucination_rate"],
            "empty_output_rate": strict["empty_output_rate"],
            "truncation_rate": strict["truncation_rate"],
            "repetitive_output_rate": strict["repetitive_output_rate"],
            "failure_counts": strict["failure_counts"],
            "latency_seconds_mean": strict["latency_seconds_mean"],
            "latency_seconds_max": strict["latency_seconds_max"],
            "peak_gpu_memory_mb": strict["peak_gpu_memory_mb"],
        },
        "semantic_metric": semantic_metric,
        "interpretation": {
            "bertscore_is_accuracy": False,
            "threshold_status": "not_calibrated",
            "rule": "Report BERTScore with semantic coverage; never use it to hide invalid JSON.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--semantic-report", type=Path, required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    strict_path = args.summary.resolve()
    semantic_path = args.semantic_report.resolve()
    strict = json.loads(strict_path.read_text(encoding="utf-8"))
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    report = build_unified_report(
        strict,
        semantic,
        candidate_id=args.candidate_id,
        split=args.split,
    )
    report["source_artifacts"] = {
        "strict_summary": str(strict_path),
        "strict_summary_sha256": sha256_file(strict_path),
        "semantic_report": str(semantic_path),
        "semantic_report_sha256": sha256_file(semantic_path),
    }
    output = args.output.resolve()
    write_json_atomic(output, report, args.force)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"output={output}")
    print("UNIFIED_EVALUATION_REPORT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
