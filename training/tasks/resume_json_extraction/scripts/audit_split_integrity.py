#!/usr/bin/env python3
"""Audit fixed dataset splits for duplicates, leakage, and distribution drift.

Read-only: source JSONL files and images are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


SPLITS = ("train", "validation", "test")
EXPECTED_COUNTS = {"train": 800, "validation": 100, "test": 100}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"expected object at {path}:{line_number}")
            value["_line"] = line_number
            rows.append(value)
    return rows


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def normalized_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip()


def body_target(target: Any) -> str:
    """Remove identity/contact fields for a stronger near-duplicate signal."""
    if not isinstance(target, dict):
        return canonical(target)
    copied = json.loads(canonical(target))
    basics = copied.get("basics")
    if isinstance(basics, dict):
        for field in ("name", "email", "phone"):
            basics.pop(field, None)
    return normalized_text(canonical(copied))


def target_token_count(target: Any) -> int:
    return len(re.findall(r"\b[\w+#.-]+\b", canonical(target)))


def grouped_duplicates(records: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        value = record.get(key)
        if value:
            groups[str(value)].append(record)
    output = []
    for fingerprint, group in groups.items():
        split_names = sorted({item["split"] for item in group})
        if len(group) > 1:
            output.append(
                {
                    "fingerprint": fingerprint,
                    "count": len(group),
                    "cross_split": len(split_names) > 1,
                    "splits": split_names,
                    "samples": [item["sample_id"] for item in group],
                }
            )
    return output


def near_duplicate_pairs(records: list[dict[str, Any]], limit: int = 100) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for index, left in enumerate(records):
        for right in records[index + 1 :]:
            if left["split"] == right["split"]:
                continue
            left_text = left["body_target"]
            right_text = right["body_target"]
            if not left_text or not right_text:
                continue
            length_ratio = min(len(left_text), len(right_text)) / max(len(left_text), len(right_text))
            if length_ratio < 0.88:
                continue
            # Downsample first; full SequenceMatcher on thousands of long
            # pairs is unnecessarily expensive for this audit.
            coarse = SequenceMatcher(None, left_text[::8], right_text[::8], autojunk=False)
            if coarse.quick_ratio() < 0.90:
                continue
            matcher = SequenceMatcher(None, left_text, right_text, autojunk=False)
            score = matcher.ratio()
            if score >= 0.90:
                pairs.append(
                    {
                        "score": round(score, 6),
                        "left": left["sample_id"],
                        "left_split": left["split"],
                        "right": right["sample_id"],
                        "right_split": right["split"],
                    }
                )
    pairs.sort(key=lambda item: item["score"], reverse=True)
    return pairs[:limit]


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
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    split_dir = dataset_root / "data" / "splits"
    records: list[dict[str, Any]] = []
    split_reports: dict[str, Any] = {}
    errors: list[str] = []

    for split in SPLITS:
        path = split_dir / f"{split}.jsonl"
        if not path.is_file():
            errors.append(f"missing_split_file:{path}")
            continue
        rows = read_jsonl(path)
        split_records: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            declared = item.get("split")
            if declared != split:
                errors.append(f"declared_split_mismatch:{split}:{item.get('sample_id')}:{declared}")
            item["split"] = split
            item["target_sha256"] = sha256_bytes(canonical(item.get("target")).encode("utf-8"))
            item["body_target"] = body_target(item.get("target"))
            item["body_sha256"] = sha256_bytes(item["body_target"].encode("utf-8"))
            image = item.get("image")
            image_path = dataset_root / str(image) if image else None
            item["image_sha256"] = sha256_file(image_path) if image_path else None
            if image_path and item["image_sha256"] is None:
                errors.append(f"missing_image:{split}:{item.get('sample_id')}:{image}")
            split_records.append(item)
            records.append(item)
        ids = [str(row.get("sample_id")) for row in split_records]
        token_counts = [target_token_count(row.get("target")) for row in split_records]
        split_reports[split] = {
            "path": str(path),
            "row_count": len(split_records),
            "expected_count": EXPECTED_COUNTS[split],
            "count_ok": len(split_records) == EXPECTED_COUNTS[split],
            "unique_sample_ids": len(set(ids)),
            "duplicate_sample_ids": sorted(sample_id for sample_id, count in Counter(ids).items() if count > 1),
            "target_token_count": {
                "min": min(token_counts) if token_counts else 0,
                "max": max(token_counts) if token_counts else 0,
                "mean": round(sum(token_counts) / len(token_counts), 3) if token_counts else 0,
            },
        }

    duplicate_reports = {
        "duplicate_sample_ids": grouped_duplicates(records, "sample_id"),
        "duplicate_resume_ids": grouped_duplicates(records, "resume_id"),
        "duplicate_target_hashes": grouped_duplicates(records, "target_sha256"),
        "duplicate_body_hashes": grouped_duplicates(records, "body_sha256"),
        "duplicate_image_hashes": grouped_duplicates(records, "image_sha256"),
    }
    cross_split_duplicates = [
        {"kind": key, **item}
        for key, values in duplicate_reports.items()
        for item in values
        if item["cross_split"]
    ]
    report = {
        "version": 1,
        "created_at": utc_now(),
        "dataset_root": str(dataset_root),
        "split_dir": str(split_dir),
        "read_only": True,
        "split_reports": split_reports,
        "total_rows": len(records),
        "unique_resume_ids": len({str(row.get("resume_id")) for row in records}),
        **duplicate_reports,
        "cross_split_duplicates": cross_split_duplicates,
        "near_duplicate_body_pairs": near_duplicate_pairs(records),
        "errors": errors,
    }
    report["pass"] = not errors and not cross_split_duplicates and not any(
        not value["count_ok"] or value["duplicate_sample_ids"] for value in split_reports.values()
    )
    write_json(args.output.resolve(), report, args.force)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"output={args.output.resolve()}")
    print("SPLIT_INTEGRITY_AUDIT_OK" if report["pass"] else "SPLIT_INTEGRITY_AUDIT_WARN")
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
