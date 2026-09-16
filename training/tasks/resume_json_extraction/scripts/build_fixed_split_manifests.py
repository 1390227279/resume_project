#!/usr/bin/env python3
"""Build immutable sidecar manifests from existing fixed train/validation splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


TASK_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_task_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else TASK_ROOT / path


def load_jsonl(path: Path, expected_split: str) -> list[dict[str, Any]]:
    rows = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "")
            if not sample_id or sample_id in seen_ids:
                raise RuntimeError(f"missing or duplicate sample_id at {path}:{line_number}")
            if str(row.get("split") or "") != expected_split:
                raise RuntimeError(f"wrong split at {path}:{line_number}")
            seen_ids.add(sample_id)
            rows.append(row)
    return rows


def atomic_write(path: Path, value: dict[str, Any], force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"manifest already exists: {path}; pass --force to replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    paths = config["paths"]
    dataset_root = Path(paths["dataset_root"]).resolve()
    required_sections = tuple(config["output_contract"]["required_nonempty_sections"])
    config_hash = sha256_file(config_path)
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    specifications = (
        (
            "train",
            resolve_task_path(paths["train_data"]),
            resolve_task_path(paths["sample_ids"]),
            int(config["selection"]["sample_count"]),
        ),
        (
            str(config["validation"].get("split", "validation")),
            resolve_task_path(paths["validation_data"]),
            resolve_task_path(paths["validation_sample_ids"]),
            int(config["validation"]["sample_count"]),
        ),
    )
    summaries = {}
    split_ids: dict[str, set[str]] = {}
    for split, data_path, output_path, expected_count in specifications:
        rows = load_jsonl(data_path, split)
        if len(rows) != expected_count:
            raise RuntimeError(f"{split} count mismatch: {len(rows)} != {expected_count}")
        missing_images = [row["image"] for row in rows if not (dataset_root / row["image"]).is_file()]
        if missing_images:
            raise RuntimeError(f"{split} images missing: {missing_images[:5]}")
        coverage = {
            section: sum(bool(row["target"].get(section)) for row in rows)
            for section in required_sections
        }
        if any(value == 0 for value in coverage.values()):
            raise RuntimeError(f"{split} lacks coverage for a required section: {coverage}")
        sample_ids = [str(row["sample_id"]) for row in rows]
        split_ids[split] = set(sample_ids)
        manifest = {
            "version": 2,
            "experiment_id": str(config["experiment"]["id"]),
            "created_at": created_at,
            "split": split,
            "selection_method": "existing_fixed_split_order",
            "sample_count": len(rows),
            "source_data_sha256": sha256_file(data_path),
            "config_sha256": config_hash,
            "section_nonempty_counts": coverage,
            "sample_ids": sample_ids,
        }
        atomic_write(output_path, manifest, args.force)
        summaries[split] = {
            "manifest": str(output_path),
            "sample_count": len(rows),
            "source_data_sha256": manifest["source_data_sha256"],
            "section_nonempty_counts": coverage,
        }
    if split_ids[specifications[0][0]] & split_ids[specifications[1][0]]:
        raise RuntimeError("train and validation manifests overlap")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print("FIXED_SPLIT_MANIFESTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

