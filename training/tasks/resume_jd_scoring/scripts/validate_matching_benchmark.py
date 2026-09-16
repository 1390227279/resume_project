#!/usr/bin/env python3
"""Validate the fixed JD-resume matching benchmark without changing source data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REQUIRED_SECTIONS = {"basics", "work", "education", "projects", "skills"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_target(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict) and isinstance(value.get("target"), dict):
        value = value["target"]
    if not isinstance(value, dict):
        raise ValueError("GT JSON root is not an object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark-root",
        default="/root/resume/data/matching_benchmark",
    )
    parser.add_argument(
        "--output",
        default=(
            "/root/resume/training/tasks/resume_jd_scoring/"
            "runs/matching_benchmark_validation.json"
        ),
    )
    args = parser.parse_args()

    root = Path(args.benchmark_root).resolve()
    errors: list[str] = []
    report: dict[str, Any] = {
        "benchmark_root": str(root),
        "files": {},
        "counts": {},
        "checks": {},
    }

    required_files = {
        "jd_manifest": root / "manifests/jd_manifest.csv",
        "pair_manifest": root / "manifests/pair_manifest.csv",
        "resume_manifest": root / "manifests/resume_manifest.csv",
        "labels": root / "labels/matching_labels.csv",
        "schema": root / "schema/resume-gt.schema.json",
    }
    for name, path in required_files.items():
        if not path.is_file():
            errors.append(f"missing file: {path}")
        else:
            report["files"][name] = {
                "path": str(path),
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
            }

    if errors:
        print(json.dumps({"errors": errors, **report}, ensure_ascii=False, indent=2))
        return 1

    jd_rows = read_csv(required_files["jd_manifest"])
    pair_rows = read_csv(required_files["pair_manifest"])
    resume_rows = read_csv(required_files["resume_manifest"])
    label_rows = read_csv(required_files["labels"])

    report["counts"] = {
        "jds": len(jd_rows),
        "pairs": len(pair_rows),
        "resumes": len(resume_rows),
        "labels": len(label_rows),
    }

    jd_ids = {row.get("jd_id", "") for row in jd_rows}
    resume_ids = {row.get("resume_id", "") for row in resume_rows}
    pair_keys = {
        (row.get("jd_id", ""), row.get("resume_id", ""), row.get("pair_id", ""))
        for row in pair_rows
    }
    label_keys = {
        (row.get("jd_id", ""), row.get("resume_id", ""), row.get("pair_id", ""))
        for row in label_rows
    }

    if len(jd_ids) != 10 or jd_ids != {f"JD_{i:03d}" for i in range(1, 11)}:
        errors.append(f"expected JD_001..JD_010, got {sorted(jd_ids)}")
    if len(resume_ids) != 69 or "" in resume_ids:
        errors.append(f"expected 69 unique resume IDs, got {len(resume_ids)}")
    if len(pair_rows) != 150 or len(pair_keys) != 150:
        errors.append("pair_manifest must contain 150 unique pairs")
    if len(label_rows) != 150 or len(label_keys) != 150:
        errors.append("matching_labels.csv must contain 150 unique labels")
    if pair_keys != label_keys:
        errors.append("pair_manifest and matching_labels keys differ")
    if "match_level" in (pair_rows[0] if pair_rows else {}):
        errors.append("pair_manifest.csv must not contain match_level")

    pairs_by_jd: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in pair_rows:
        pairs_by_jd[row.get("jd_id", "")].append(row)
        if row.get("split") != "test":
            errors.append(f"pair is not marked test: {row}")
    labels_by_key = {
        (row.get("jd_id", ""), row.get("resume_id", ""), row.get("pair_id", "")): row
        for row in label_rows
    }
    for jd_id in sorted(jd_ids):
        rows = pairs_by_jd.get(jd_id, [])
        if len(rows) != 15:
            errors.append(f"{jd_id} has {len(rows)} pairs, expected 15")
        grades = Counter(
            int(labels_by_key[(r["jd_id"], r["resume_id"], r["pair_id"])]["match_level"])
            for r in rows
            if (r["jd_id"], r["resume_id"], r["pair_id"]) in labels_by_key
        )
        if grades != Counter({1: 3, 2: 3, 3: 3, 4: 3, 5: 3}):
            errors.append(f"{jd_id} grade distribution is {dict(grades)}")

    missing_assets: list[str] = []
    schema_failures: list[str] = []
    for row in resume_rows:
        resume_id = row.get("resume_id", "")
        image = root / "resumes/images" / f"{resume_id}.png"
        raw_text = root / "resumes/raw_text" / f"{resume_id}.txt"
        gt_json = root / "resumes/gt_json" / f"{resume_id}.json"
        for path in (image, raw_text, gt_json):
            if not path.is_file():
                missing_assets.append(str(path))
        if gt_json.is_file():
            try:
                target = load_target(gt_json)
                missing = sorted(REQUIRED_SECTIONS - set(target))
                if missing:
                    schema_failures.append(f"{resume_id}: missing {missing}")
            except Exception as exc:
                schema_failures.append(f"{resume_id}: {type(exc).__name__}: {exc}")

    report["checks"]["missing_assets"] = missing_assets
    report["checks"]["schema_failures"] = schema_failures
    if missing_assets:
        errors.append(f"missing assets: {len(missing_assets)}")
    if schema_failures:
        errors.append(f"GT JSON basic schema failures: {len(schema_failures)}")

    report["checks"]["annotation_status"] = dict(
        Counter(row.get("annotation_status", "") for row in label_rows)
    )
    report["checks"]["annotator_ids"] = dict(
        Counter(row.get("annotator_id", "") for row in label_rows)
    )
    report["errors"] = errors

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"report={output}")
    if errors:
        print("MATCHING_BENCHMARK_VALIDATION_FAILED")
        return 1
    print("MATCHING_BENCHMARK_VALIDATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

