#!/usr/bin/env python3
"""Classify strict Schema failures from saved predictions without model inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from metrics import (
    BASICS_FIELDS,
    EDUCATION_FIELDS,
    SKILL_FIELDS,
    TOP_FIELDS,
    WORK_FIELDS,
    extract_first_json_object,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"invalid object at {path}:{line_number}")
            records.append(value)
    return records


def add_issue(
    categories: set[str],
    issues: list[dict[str, Any]],
    category: str,
    path: str,
    **details: Any,
) -> None:
    categories.add(category)
    issues.append({"category": category, "path": path, **details})


def classify_object(
    value: Any,
    fields: set[str],
    section: str,
    path: str,
    categories: set[str],
    issues: list[dict[str, Any]],
) -> None:
    prefix = section.upper()
    if not isinstance(value, dict):
        add_issue(categories, issues, f"{prefix}_NOT_OBJECT", path, actual_type=type(value).__name__)
        return
    actual_fields = set(value)
    missing = sorted(fields - actual_fields)
    extra = sorted(actual_fields - fields)
    if missing:
        add_issue(categories, issues, f"{prefix}_MISSING_FIELDS", path, fields=missing)
    if extra:
        add_issue(categories, issues, f"{prefix}_EXTRA_FIELDS", path, fields=extra)
    wrong_types = sorted(
        field for field in fields & actual_fields if not isinstance(value[field], str)
    )
    if wrong_types:
        add_issue(
            categories,
            issues,
            f"{prefix}_FIELD_TYPE",
            path,
            fields=wrong_types,
            actual_types={field: type(value[field]).__name__ for field in wrong_types},
        )


def classify_array_section(
    value: Any,
    fields: set[str],
    section: str,
    categories: set[str],
    issues: list[dict[str, Any]],
) -> None:
    prefix = section.upper()
    if not isinstance(value, list):
        add_issue(
            categories,
            issues,
            f"{prefix}_NOT_ARRAY",
            section,
            actual_type=type(value).__name__,
        )
        return
    for index, item in enumerate(value):
        classify_object(item, fields, f"{section}_item", f"{section}[{index}]", categories, issues)


def classify_skills(
    value: Any,
    categories: set[str],
    issues: list[dict[str, Any]],
) -> None:
    if not isinstance(value, list):
        add_issue(categories, issues, "SKILLS_NOT_ARRAY", "skills", actual_type=type(value).__name__)
        return
    for index, item in enumerate(value):
        path = f"skills[{index}]"
        if not isinstance(item, dict):
            add_issue(
                categories,
                issues,
                "SKILLS_ITEM_NOT_OBJECT",
                path,
                actual_type=type(item).__name__,
            )
            continue
        actual_fields = set(item)
        missing = sorted(SKILL_FIELDS - actual_fields)
        extra = sorted(actual_fields - SKILL_FIELDS)
        if missing:
            add_issue(categories, issues, "SKILLS_ITEM_MISSING_FIELDS", path, fields=missing)
        if extra:
            add_issue(categories, issues, "SKILLS_ITEM_EXTRA_FIELDS", path, fields=extra)
        if "name" in item and not isinstance(item["name"], str):
            add_issue(
                categories,
                issues,
                "SKILLS_NAME_TYPE",
                f"{path}.name",
                actual_type=type(item["name"]).__name__,
            )
        if "keywords" in item:
            keywords = item["keywords"]
            if not isinstance(keywords, list):
                add_issue(
                    categories,
                    issues,
                    "SKILLS_KEYWORDS_NOT_ARRAY",
                    f"{path}.keywords",
                    actual_type=type(keywords).__name__,
                )
            elif any(not isinstance(keyword, str) for keyword in keywords):
                add_issue(
                    categories,
                    issues,
                    "SKILLS_KEYWORD_TYPE",
                    f"{path}.keywords",
                    actual_types=sorted({type(keyword).__name__ for keyword in keywords}),
                )


def classify_schema_failure(
    value: dict[str, Any] | None,
    truncated: bool,
    json_error: dict[str, Any] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    categories: set[str] = set()
    issues: list[dict[str, Any]] = []
    if truncated:
        add_issue(categories, issues, "GENERATION_TRUNCATED", "$", reason="max_new_tokens")
    if value is None:
        add_issue(
            categories,
            issues,
            "ROOT_JSON_SYNTAX_ERROR" if json_error else "JSON_OBJECT_NOT_FOUND",
            "$",
            **(json_error or {}),
        )
        return sorted(categories), issues

    actual_top = set(value)
    missing_top = sorted(TOP_FIELDS - actual_top)
    extra_top = sorted(actual_top - TOP_FIELDS)
    if missing_top:
        add_issue(categories, issues, "TOP_LEVEL_MISSING_FIELDS", "$", fields=missing_top)
    if extra_top:
        add_issue(categories, issues, "TOP_LEVEL_EXTRA_FIELDS", "$", fields=extra_top)
    flattened_basics = sorted(BASICS_FIELDS & actual_top)
    if flattened_basics:
        add_issue(
            categories,
            issues,
            "BASICS_FLATTENED_TO_TOP_LEVEL",
            "$",
            fields=flattened_basics,
        )

    if "basics" in value:
        classify_object(value["basics"], BASICS_FIELDS, "basics", "basics", categories, issues)
    if "work" in value:
        classify_array_section(value["work"], WORK_FIELDS, "work", categories, issues)
    if "education" in value:
        classify_array_section(
            value["education"], EDUCATION_FIELDS, "education", categories, issues
        )
    if "skills" in value:
        classify_skills(value["skills"], categories, issues)

    if not categories:
        add_issue(categories, issues, "UNCLASSIFIED_SCHEMA_FAILURE", "$")
    return sorted(categories), issues


def write_json(path: Path, value: Any, force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"output already exists; pass --force to replace it: {path}")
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
    parser = argparse.ArgumentParser(description="Classify saved strict Schema failures.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    predictions_path = run_dir / "predictions.jsonl"
    output_path = (args.output or (run_dir / "schema_failure_diagnosis.json")).resolve()
    records = read_jsonl(predictions_path)
    failed = [record for record in records if not bool(record.get("schema_valid"))]
    categories = Counter()
    samples = []
    for record in failed:
        raw_output = str(record.get("raw_output") or "")
        parsed = extract_first_json_object(raw_output)
        json_error = None
        if parsed is None and "{" in raw_output:
            root_text = raw_output[raw_output.find("{") :]
            try:
                json.JSONDecoder().raw_decode(root_text)
            except json.JSONDecodeError as error:
                json_error = {
                    "message": error.msg,
                    "line": error.lineno,
                    "column": error.colno,
                    "position": error.pos,
                }
        sample_categories, issues = classify_schema_failure(
            parsed, bool(record.get("truncated")), json_error
        )
        categories.update(sample_categories)
        samples.append(
            {
                "sample_id": record.get("sample_id"),
                "output_tokens": record.get("output_tokens"),
                "generation_stop_reason": record.get("generation_stop_reason"),
                "repeat_ratio": (record.get("repetition") or {}).get("repeat_ratio"),
                "top_level_fields": sorted(parsed) if isinstance(parsed, dict) else None,
                "categories": sample_categories,
                "issues": issues,
            }
        )

    report = {
        "version": 1,
        "created_at": utc_now(),
        "run_dir": str(run_dir),
        "predictions_sha256": sha256_file(predictions_path),
        "sample_count": len(records),
        "schema_failure_count": len(failed),
        "schema_failure_rate": len(failed) / len(records) if records else 0.0,
        "category_counts": dict(sorted(categories.items())),
        "samples": samples,
    }
    write_json(output_path, report, args.force)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"output={output_path}")
    print("SCHEMA_FAILURE_DIAGNOSIS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
