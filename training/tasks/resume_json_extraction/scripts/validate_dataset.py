#!/usr/bin/env python3
"""Validate prepared OCR JSON extraction data with no third-party validator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml


TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = TASK_ROOT / "configs" / "task.yaml"
SPLIT_ORDER = ("train", "validation", "test")
RECORD_FIELDS = {
    "sample_id",
    "resume_id",
    "split",
    "image",
    "prompt",
    "target",
    "messages",
    "metadata",
}


class ValidationFailure(RuntimeError):
    pass


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValidationFailure("task config must be an object")
    return value


def resolve_task_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else TASK_ROOT / path


def require_exact_keys(value: Any, expected: set[str], context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationFailure(f"{context} must be an object")
    actual = set(value)
    if actual != expected:
        raise ValidationFailure(
            f"{context} fields mismatch: missing={sorted(expected-actual)} "
            f"extra={sorted(actual-expected)}"
        )
    return value


def require_string_fields(value: Any, fields: set[str], context: str) -> None:
    item = require_exact_keys(value, fields, context)
    for field in fields:
        if not isinstance(item[field], str):
            raise ValidationFailure(f"{context}.{field} must be a string")


def validate_target(target: Any, schema: dict[str, Any], context: str) -> None:
    top_fields = set(schema["required"])
    target = require_exact_keys(target, top_fields, context)
    basics_fields = set(schema["properties"]["basics"]["required"])
    require_string_fields(target["basics"], basics_fields, f"{context}.basics")

    for section in sorted(top_fields - {"basics"}):
        section_schema = schema["properties"][section]
        if section_schema.get("type") != "array":
            raise ValidationFailure(f"unsupported schema section type: {section}")
        values = target[section]
        if not isinstance(values, list):
            raise ValidationFailure(f"{context}.{section} must be an array")
        item_schema = section_schema["items"]
        item_fields = set(item_schema["required"])
        list_fields = {
            field
            for field, field_schema in item_schema["properties"].items()
            if field_schema.get("type") == "array"
        }
        for index, item in enumerate(values):
            item_context = f"{context}.{section}[{index}]"
            item = require_exact_keys(item, item_fields, item_context)
            for field in item_fields:
                if field in list_fields:
                    values = item[field]
                    if not isinstance(values, list) or not all(
                        isinstance(value, str) for value in values
                    ):
                        raise ValidationFailure(
                            f"{item_context}.{field} must be an array of strings"
                        )
                elif not isinstance(item[field], str):
                    raise ValidationFailure(f"{item_context}.{field} must be a string")


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = stream.name
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config = load_yaml(args.config.resolve())
    paths = config["paths"]
    dataset_root = Path(paths["dataset_root"]).resolve()
    prepared_dir = resolve_task_path(paths["prepared_data_dir"]).resolve()
    schema_path = resolve_task_path(paths["schema"]).resolve()
    with schema_path.open(encoding="utf-8") as stream:
        schema = json.load(stream)

    expected_counts = config["dataset"]["expected_unique_counts"]
    allowed_privacy = set(config["dataset"]["allowed_privacy_levels"])
    expected_prompt = str(config["prompt"]).strip()
    report: dict[str, Any] = {
        "task_id": config["task"]["id"],
        "schema": str(schema_path),
        "splits": {},
        "split_overlaps": {},
    }
    split_ids: dict[str, set[str]] = {}
    split_images: dict[str, set[str]] = {}

    for split in SPLIT_ORDER:
        path = prepared_dir / f"{split}.jsonl"
        ids: set[str] = set()
        images: set[str] = set()
        digest = hashlib.sha256()
        row_count = 0
        target_lengths = []
        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                digest.update(raw_line)
                if not raw_line.strip():
                    continue
                row_count += 1
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError as error:
                    raise ValidationFailure(f"{path}:{line_number}: invalid JSON") from error
                row = require_exact_keys(row, RECORD_FIELDS, f"{path}:{line_number}")
                resume_id = row["resume_id"]
                if not isinstance(resume_id, str) or not resume_id:
                    raise ValidationFailure(f"{path}:{line_number}: invalid resume_id")
                if resume_id in ids:
                    raise ValidationFailure(f"{path}:{line_number}: duplicate resume_id")
                ids.add(resume_id)
                if row["sample_id"] != f"OCRJSON_{resume_id}":
                    raise ValidationFailure(f"{path}:{line_number}: sample_id mismatch")
                if row["split"] != split:
                    raise ValidationFailure(f"{path}:{line_number}: split mismatch")
                if row["prompt"] != expected_prompt:
                    raise ValidationFailure(f"{path}:{line_number}: prompt mismatch")

                image = row["image"]
                if not isinstance(image, str) or not image:
                    raise ValidationFailure(f"{path}:{line_number}: invalid image")
                resolved_image = (dataset_root / image).resolve()
                try:
                    resolved_image.relative_to(dataset_root)
                except ValueError as error:
                    raise ValidationFailure(
                        f"{path}:{line_number}: image escapes dataset root"
                    ) from error
                if not resolved_image.is_file():
                    raise ValidationFailure(f"{path}:{line_number}: image missing")
                if image in images:
                    raise ValidationFailure(f"{path}:{line_number}: duplicate image")
                images.add(image)

                validate_target(row["target"], schema, f"{path}:{line_number}.target")
                target_text = json.dumps(
                    row["target"], ensure_ascii=False, separators=(",", ":")
                )
                target_lengths.append(len(target_text))
                messages = row["messages"]
                if not isinstance(messages, list) or len(messages) != 2:
                    raise ValidationFailure(f"{path}:{line_number}: invalid messages")
                if messages[0] != {
                    "role": "user",
                    "content": f"<image>\n{expected_prompt}",
                }:
                    raise ValidationFailure(f"{path}:{line_number}: user message mismatch")
                if messages[1] != {"role": "assistant", "content": target_text}:
                    raise ValidationFailure(
                        f"{path}:{line_number}: assistant message mismatch"
                    )
                metadata = row["metadata"]
                if not isinstance(metadata, dict):
                    raise ValidationFailure(f"{path}:{line_number}: invalid metadata")
                if metadata.get("privacy_level") not in allowed_privacy:
                    raise ValidationFailure(
                        f"{path}:{line_number}: privacy level is not allowed"
                    )
                forbidden = {"jd", "evaluation", "scores"} & set(row)
                if forbidden:
                    raise ValidationFailure(
                        f"{path}:{line_number}: forbidden fields {sorted(forbidden)}"
                    )

        expected = int(expected_counts[split])
        if row_count != expected:
            raise ValidationFailure(f"{split}: expected {expected}, got {row_count}")
        if len(images) != row_count:
            raise ValidationFailure(f"{split}: image count mismatch")
        split_ids[split] = ids
        split_images[split] = images
        ordered_lengths = sorted(target_lengths)
        report["splits"][split] = {
            "rows": row_count,
            "unique_resume_ids": len(ids),
            "unique_images": len(images),
            "sha256": digest.hexdigest(),
            "target_chars_min": min(ordered_lengths),
            "target_chars_median": ordered_lengths[len(ordered_lengths) // 2],
            "target_chars_p95": ordered_lengths[int(len(ordered_lengths) * 0.95)],
            "target_chars_max": max(ordered_lengths),
        }
        print(f"{split}: rows={row_count} images={len(images)} schema_valid={row_count}")

    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        resume_overlap = sorted(split_ids[left] & split_ids[right])
        image_overlap = sorted(split_images[left] & split_images[right])
        report["split_overlaps"][f"{left}__{right}"] = {
            "resume_ids": resume_overlap,
            "images": image_overlap,
        }
        if resume_overlap or image_overlap:
            raise ValidationFailure(f"split leakage between {left} and {right}")

    report_path = resolve_task_path(paths["runs_dir"]) / "dataset_validation_report.json"
    atomic_write_json(report_path, report)
    print(f"report={report_path}")
    print("DATASET_VALIDATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
