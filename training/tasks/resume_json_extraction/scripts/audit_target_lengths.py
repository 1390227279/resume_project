#!/usr/bin/env python3
"""Audit target-token lengths without loading DeepSeek-OCR or using a GPU."""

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
DEFAULT_CONFIG = TASK_ROOT / "configs" / "task.yaml"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_task_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else TASK_ROOT / path


def percentile(sorted_values: list[int], probability: float) -> int:
    if not sorted_values:
        return 0
    index = round((len(sorted_values) - 1) * probability)
    return sorted_values[index]


def read_rows(path: Path, expected_split: str) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise RuntimeError(f"invalid object at {path}:{line_number}")
            sample_id = str(row.get("sample_id") or "")
            if not sample_id or sample_id in seen:
                raise RuntimeError(f"missing or duplicate sample ID at {path}:{line_number}")
            if row.get("split") != expected_split:
                raise RuntimeError(
                    f"split mismatch at {path}:{line_number}: {row.get('split')!r}"
                )
            if not isinstance(row.get("target"), dict):
                raise RuntimeError(f"missing target object at {path}:{line_number}")
            seen.add(sample_id)
            rows.append(row)
    return rows


def section_count(target: dict[str, Any], name: str) -> int:
    value = target.get(name)
    return len(value) if isinstance(value, list) else 0


def summarize_split(
    path: Path,
    split: str,
    tokenizer: Any,
    limits: list[int],
) -> dict[str, Any]:
    rows = read_rows(path, split)
    samples = []
    for row in rows:
        target_text = json.dumps(
            row["target"], ensure_ascii=False, separators=(",", ":"), sort_keys=False
        )
        token_count = len(tokenizer.encode(target_text, add_special_tokens=False)) + 1
        samples.append(
            {
                "sample_id": row["sample_id"],
                "image": row.get("image"),
                "target_tokens_with_eos": token_count,
                "work_items": section_count(row["target"], "work"),
                "education_items": section_count(row["target"], "education"),
                "skill_items": section_count(row["target"], "skills"),
            }
        )
    lengths = sorted(sample["target_tokens_with_eos"] for sample in samples)
    coverage = {}
    for limit in limits:
        included = sum(length <= limit for length in lengths)
        coverage[str(limit)] = {
            "included": included,
            "excluded": len(lengths) - included,
            "coverage_rate": included / len(lengths) if lengths else 0.0,
        }
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "sample_count": len(samples),
        "target_tokens_with_eos": {
            "min": min(lengths, default=0),
            "p25": percentile(lengths, 0.25),
            "p50": percentile(lengths, 0.50),
            "p75": percentile(lengths, 0.75),
            "p90": percentile(lengths, 0.90),
            "p95": percentile(lengths, 0.95),
            "p99": percentile(lengths, 0.99),
            "max": max(lengths, default=0),
        },
        "limit_coverage": coverage,
        "section_nonempty_counts": {
            section: sum(section_count(row["target"], section) > 0 for row in rows)
            for section in ("work", "education", "skills")
        },
        "longest_samples": sorted(
            samples,
            key=lambda sample: (-sample["target_tokens_with_eos"], sample["sample_id"]),
        )[:10],
    }


def write_json(path: Path, value: Any, force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"output already exists; pass --force to replace it: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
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
    parser = argparse.ArgumentParser(
        description="Audit train/validation target lengths; held-out test is never read."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "validation"), default=("train", "validation")
    )
    parser.add_argument("--limits", nargs="+", type=int, default=(512, 768, 1024, 1536))
    parser.add_argument("--output", type=Path, default=TASK_ROOT / "runs" / "target_length_audit_v1.json")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if any(limit <= 0 for limit in args.limits):
        raise RuntimeError("all token limits must be positive")
    config_path = args.config.resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise RuntimeError("task config must be an object")

    # Import only the tokenizer and explicitly hide GPUs: this audit never loads a model.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from transformers import AutoTokenizer

    model_path = Path(config["baseline"]["base_model"]).resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    prepared_dir = resolve_task_path(config["paths"]["prepared_data_dir"])
    splits = {
        split: summarize_split(
            prepared_dir / f"{split}.jsonl", split, tokenizer, sorted(set(args.limits))
        )
        for split in args.splits
    }
    report = {
        "version": 1,
        "created_at": utc_now(),
        "task_id": config["task"]["id"],
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "tokenizer_root": str(model_path),
        "tokenizer_json_sha256": sha256_file(model_path / "tokenizer.json"),
        "held_out_test_read": False,
        "splits": splits,
    }
    output_path = args.output.resolve()
    write_json(output_path, report, args.force)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"output={output_path}")
    print("TARGET_LENGTH_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
