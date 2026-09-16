#!/usr/bin/env python3
"""Build one image-to-JSON sample per resume without touching source data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import yaml


TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = TASK_ROOT / "configs" / "task.yaml"
SPLIT_ORDER = ("train", "validation", "test")

BASICS_FIELDS = ("name", "label", "email", "phone")
WORK_FIELDS = ("name", "position", "startDate", "endDate", "summary")
EDUCATION_FIELDS = (
    "institution",
    "area",
    "studyType",
    "startDate",
    "endDate",
)
PROJECT_FIELDS = ("name", "description", "startDate", "endDate", "keywords")
SUPPORTED_TOP_LEVEL_FIELDS = ("basics", "work", "education", "projects", "skills")


class PreparationError(RuntimeError):
    pass


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise PreparationError("task.yaml must contain one mapping")
    return config


def resolve_task_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else TASK_ROOT / path


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    raise PreparationError(f"expected scalar text, received {type(value).__name__}")


def project_mapping(value: Any, fields: Iterable[str], context: str) -> dict[str, str]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise PreparationError(f"{context} must be an object")
    return {field: as_text(value.get(field)) for field in fields}


def project_mapping_list(value: Any, fields: Iterable[str], context: str) -> list[dict[str, str]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise PreparationError(f"{context} must be an array")
    result = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise PreparationError(f"{context}[{index}] must be an object")
        result.append(project_mapping(item, fields, f"{context}[{index}]"))
    return result


def project_skills(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise PreparationError("skills must be an array")
    result = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise PreparationError(f"skills[{index}] must be an object")
        raw_keywords = item.get("keywords")
        if raw_keywords is None:
            raw_keywords = []
        if not isinstance(raw_keywords, list):
            raise PreparationError(f"skills[{index}].keywords must be an array")
        result.append(
            {
                "name": as_text(item.get("name")),
                "keywords": [as_text(keyword) for keyword in raw_keywords],
            }
        )
    return result


def project_string_list(value: Any, context: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise PreparationError(f"{context} must be an array")
    return [as_text(item) for item in value]


def project_projects(value: Any) -> list[dict[str, Any]]:
    """Accept canonical v2 projects and legacy JSON Resume project fields."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise PreparationError("projects must be an array")
    result = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise PreparationError(f"projects[{index}] must be an object")
        keywords = item.get("keywords")
        if keywords is None:
            keywords = item.get("technologies")
        result.append(
            {
                "name": as_text(item.get("name")),
                "description": as_text(item.get("description") or item.get("summary")),
                "startDate": as_text(item.get("startDate")),
                "endDate": as_text(item.get("endDate")),
                "keywords": project_string_list(
                    keywords, f"projects[{index}].keywords"
                ),
            }
        )
    return result


def project_resume(
    value: Any, top_level_fields: Iterable[str] = ("basics", "work", "education", "skills")
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PreparationError("output.resume_json must be an object")
    fields = tuple(top_level_fields)
    unsupported = sorted(set(fields) - set(SUPPORTED_TOP_LEVEL_FIELDS))
    if unsupported:
        raise PreparationError(f"unsupported output fields: {unsupported}")
    projected = {
        "basics": project_mapping(value.get("basics"), BASICS_FIELDS, "basics"),
        "work": project_mapping_list(value.get("work"), WORK_FIELDS, "work"),
        "education": project_mapping_list(
            value.get("education"),
            EDUCATION_FIELDS,
            "education",
        ),
        "projects": project_projects(value.get("projects")),
        "skills": project_skills(value.get("skills")),
    }
    return {field: projected[field] for field in fields}


def nested_value(record: dict[str, Any], dotted_key: str) -> Any:
    value: Any = record
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise PreparationError(f"missing required source key: {dotted_key}")
        value = value[part]
    return value


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = stream.name
            for row in rows:
                encoded = (compact_json(row) + "\n").encode("utf-8")
                stream.write(encoded)
                digest.update(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
    return digest.hexdigest()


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


def prepare_split(
    *,
    split: str,
    source_file: Path,
    dataset_root: Path,
    group_key: str,
    image_key: str,
    target_key: str,
    prompt: str,
    allowed_privacy_levels: set[str],
    top_level_fields: tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_resume: dict[str, dict[str, Any]] = {}
    target_fingerprints: dict[str, str] = {}
    source_rows = 0

    with source_file.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            source_rows += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise PreparationError(
                    f"{source_file}:{line_number}: invalid JSON"
                ) from error
            if not isinstance(record, dict):
                raise PreparationError(f"{source_file}:{line_number}: row must be object")

            resume_id = nested_value(record, group_key)
            image_path = nested_value(record, image_key)
            target = project_resume(
                nested_value(record, target_key), top_level_fields=top_level_fields
            )
            if not isinstance(resume_id, str) or not resume_id.strip():
                raise PreparationError(f"{source_file}:{line_number}: invalid resume_id")
            if not isinstance(image_path, str) or not image_path.strip():
                raise PreparationError(f"{source_file}:{line_number}: invalid image path")

            metadata = record.get("metadata")
            if not isinstance(metadata, dict):
                raise PreparationError(f"{source_file}:{line_number}: metadata missing")
            if metadata.get("split") != split:
                raise PreparationError(
                    f"{source_file}:{line_number}: metadata split mismatch"
                )
            privacy_level = metadata.get("privacy_level")
            if privacy_level not in allowed_privacy_levels:
                raise PreparationError(
                    f"{source_file}:{line_number}: disallowed privacy level {privacy_level!r}"
                )

            resolved_image = (dataset_root / image_path).resolve()
            try:
                resolved_image.relative_to(dataset_root.resolve())
            except ValueError as error:
                raise PreparationError(
                    f"{source_file}:{line_number}: image escapes dataset root"
                ) from error
            if not resolved_image.is_file():
                raise PreparationError(
                    f"{source_file}:{line_number}: missing image {image_path}"
                )

            fingerprint = hashlib.sha256(compact_json(target).encode("utf-8")).hexdigest()
            previous = target_fingerprints.get(resume_id)
            if previous is not None:
                if previous != fingerprint:
                    raise PreparationError(
                        f"{source_file}:{line_number}: duplicate resume has conflicting target"
                    )
                previous_image = by_resume[resume_id]["image"]
                if previous_image != image_path:
                    raise PreparationError(
                        f"{source_file}:{line_number}: duplicate resume has conflicting image"
                    )
                continue

            target_text = compact_json(target)
            by_resume[resume_id] = {
                "sample_id": f"OCRJSON_{resume_id}",
                "resume_id": resume_id,
                "split": split,
                "image": image_path,
                "prompt": prompt,
                "target": target,
                "messages": [
                    {"role": "user", "content": f"<image>\n{prompt}"},
                    {"role": "assistant", "content": target_text},
                ],
                "metadata": {
                    "source_type": metadata.get("source_type"),
                    "privacy_level": privacy_level,
                    "theme": metadata.get("theme"),
                    "layout_type": metadata.get("layout_type"),
                    "image_sha256": metadata.get("image_sha256"),
                },
            }
            target_fingerprints[resume_id] = fingerprint

    rows = [by_resume[key] for key in sorted(by_resume)]
    return rows, {
        "source_rows": source_rows,
        "prepared_rows": len(rows),
        "deduplicated_rows": source_rows - len(rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    paths = config["paths"]
    dataset = config["dataset"]
    dataset_root = Path(paths["dataset_root"]).resolve()
    prepared_dir = resolve_task_path(paths["prepared_data_dir"]).resolve()
    expected_counts = dataset["expected_unique_counts"]
    allowed_privacy_levels = set(dataset["allowed_privacy_levels"])
    top_level_fields = tuple(config["output_contract"]["top_level_fields"])
    prompt = str(config["prompt"]).strip()

    if not dataset_root.is_dir():
        raise PreparationError(f"dataset root not found: {dataset_root}")
    try:
        prepared_dir.relative_to(TASK_ROOT.resolve())
    except ValueError as error:
        raise PreparationError("prepared_data_dir must stay inside task root") from error

    report: dict[str, Any] = {
        "task_id": config["task"]["id"],
        "config": str(config_path),
        "dataset_root": str(dataset_root),
        "splits": {},
    }
    split_resume_ids: dict[str, set[str]] = {}

    for split in SPLIT_ORDER:
        source_file = dataset_root / paths["source_splits"][split]
        rows, split_report = prepare_split(
            split=split,
            source_file=source_file,
            dataset_root=dataset_root,
            group_key=dataset["group_key"],
            image_key=dataset["image_key"],
            target_key=dataset["target_key"],
            prompt=prompt,
            allowed_privacy_levels=allowed_privacy_levels,
            top_level_fields=top_level_fields,
        )
        expected = int(expected_counts[split])
        if len(rows) != expected:
            raise PreparationError(
                f"{split}: expected {expected} unique resumes, got {len(rows)}"
            )
        output_file = prepared_dir / f"{split}.jsonl"
        split_report["output_file"] = str(output_file)
        split_report["sha256"] = atomic_write_jsonl(output_file, rows)
        report["splits"][split] = split_report
        split_resume_ids[split] = {row["resume_id"] for row in rows}
        print(
            f"{split}: source={split_report['source_rows']} "
            f"prepared={split_report['prepared_rows']} "
            f"deduplicated={split_report['deduplicated_rows']}"
        )

    overlaps = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = sorted(split_resume_ids[left] & split_resume_ids[right])
        overlaps[f"{left}__{right}"] = overlap
        if overlap:
            raise PreparationError(f"resume leakage between {left} and {right}")
    report["split_overlaps"] = overlaps
    report_path = resolve_task_path(paths["runs_dir"]) / "preparation_report.json"
    atomic_write_json(report_path, report)
    print(f"report={report_path}")
    print("DATASET_PREPARATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
