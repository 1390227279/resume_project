#!/usr/bin/env python3
"""Build a deterministic, length-stratified training manifest without using a GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = TASK_ROOT / "configs" / "pilot128_v1.yaml"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"config must contain an object: {path}")
    return value


def resolve_task_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else TASK_ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compact_target(row: dict[str, Any]) -> str:
    target = row.get("target")
    if not isinstance(target, dict):
        raise RuntimeError(f"target is not an object: {row.get('sample_id')}")
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def required_nonempty_sections(config: dict[str, Any]) -> tuple[str, ...]:
    output_contract = config.get("output_contract") or {}
    selection = config.get("selection") or {}
    if "required_nonempty_sections" in output_contract:
        value = output_contract["required_nonempty_sections"]
    elif "required_nonempty_sections" in selection:
        value = selection["required_nonempty_sections"]
    else:
        value = ("work", "education", "skills")
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(name, str) and name for name in value
    ):
        raise RuntimeError("required_nonempty_sections must be an array of field names")
    return tuple(value)


def load_rows(path: Path, expected_split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "")
            if not sample_id:
                raise RuntimeError(f"missing sample_id at line {line_number}")
            if sample_id in seen:
                raise RuntimeError(f"duplicate sample_id: {sample_id}")
            if str(row.get("split") or "") != expected_split:
                raise RuntimeError(
                    f"unexpected split for {sample_id}: {row.get('split')} != {expected_split}"
                )
            seen.add(sample_id)
            rows.append(row)
    if not rows:
        raise RuntimeError(f"no rows found in {path}")
    return rows


def allocate_evenly(total: int, bin_count: int) -> list[int]:
    base, remainder = divmod(total, bin_count)
    return [base + (1 if index < remainder else 0) for index in range(bin_count)]


def split_sorted_rows(rows: list[dict[str, Any]], bin_count: int) -> list[list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: (int(row["target_tokens"]), str(row["sample_id"])))
    bins: list[list[dict[str, Any]]] = []
    for index in range(bin_count):
        start = len(ordered) * index // bin_count
        end = len(ordered) * (index + 1) // bin_count
        bins.append(ordered[start:end])
    return bins


def write_json_atomic(path: Path, value: dict[str, Any], force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"manifest already exists; pass --force to replace it: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    encoded = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    selection = config["selection"]
    paths = config["paths"]
    expected_split = str(selection["split"])
    sample_count = int(selection["sample_count"])
    bin_count = int(selection["length_bins"])
    min_target_tokens = int(selection.get("min_target_tokens", 1))
    max_target_tokens = int(selection["max_target_tokens"])
    seed = int(config["experiment"]["seed"])
    if sample_count <= 0:
        raise RuntimeError("selection.sample_count must be positive")
    if bin_count <= 0 or bin_count > sample_count:
        raise RuntimeError("selection.length_bins must be between 1 and sample_count")
    if min_target_tokens <= 0 or max_target_tokens < min_target_tokens:
        raise RuntimeError(
            "selection token range must satisfy 0 < min_target_tokens <= max_target_tokens"
        )

    data_path = resolve_task_path(paths["train_data"])
    model_path = Path(paths["base_model"]).resolve()
    output_path = resolve_task_path(paths["sample_ids"])
    dataset_root = Path(paths["dataset_root"]).resolve()
    if not data_path.is_file():
        raise RuntimeError(f"prepared training data does not exist: {data_path}")
    if not model_path.is_dir():
        raise RuntimeError(f"base model does not exist: {model_path}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    source_rows = load_rows(data_path, expected_split)
    eligible: list[dict[str, Any]] = []
    missing_images: list[str] = []
    excluded_too_short = 0
    excluded_too_long = 0
    for row in source_rows:
        image_path = dataset_root / str(row.get("image") or "")
        if not image_path.is_file():
            missing_images.append(str(image_path))
            continue
        # Training appends one EOS token to every target, so the manifest must
        # account for it when enforcing the same max_target_tokens boundary.
        target_tokens = len(tokenizer.encode(compact_target(row), add_special_tokens=False)) + 1
        if target_tokens < min_target_tokens:
            excluded_too_short += 1
            continue
        if target_tokens > max_target_tokens:
            excluded_too_long += 1
            continue
        candidate = dict(row)
        candidate["target_tokens"] = target_tokens
        eligible.append(candidate)
    if missing_images:
        raise RuntimeError(f"training images are missing; first entries: {missing_images[:5]}")
    if len(eligible) < sample_count:
        raise RuntimeError(
            f"only {len(eligible)} eligible rows remain for requested sample_count={sample_count}"
        )

    bins = split_sorted_rows(eligible, bin_count)
    allocations = allocate_evenly(sample_count, bin_count)
    selected: list[dict[str, Any]] = []
    bin_summaries: list[dict[str, Any]] = []
    for index, (bin_rows, requested) in enumerate(zip(bins, allocations), start=1):
        if len(bin_rows) < requested:
            raise RuntimeError(f"length bin {index} contains only {len(bin_rows)} rows")
        shuffled = list(bin_rows)
        random.Random(seed + index).shuffle(shuffled)
        chosen = shuffled[:requested]
        selected.extend(chosen)
        bin_summaries.append(
            {
                "bin": index,
                "eligible_count": len(bin_rows),
                "selected_count": len(chosen),
                "min_target_tokens": min(int(row["target_tokens"]) for row in bin_rows),
                "max_target_tokens": max(int(row["target_tokens"]) for row in bin_rows),
            }
        )

    random.Random(seed).shuffle(selected)
    sample_ids = [str(row["sample_id"]) for row in selected]
    if len(sample_ids) != sample_count or len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError("selected sample IDs are not unique or do not match sample_count")
    required_sections = required_nonempty_sections(config)
    sections = {
        name: sum(bool(row["target"][name]) for row in selected)
        for name in required_sections
    }
    if any(count == 0 for count in sections.values()):
        raise RuntimeError(f"selected samples do not cover all structured sections: {sections}")

    manifest = {
        "version": 1,
        "experiment_id": str(config["experiment"]["id"]),
        "created_at": utc_now(),
        "split": expected_split,
        "selection_method": "seeded_equal_frequency_target_token_bins",
        "seed": seed,
        "sample_count": sample_count,
        "source_row_count": len(source_rows),
        "eligible_row_count": len(eligible),
        "excluded_too_short": excluded_too_short,
        "excluded_too_long": excluded_too_long,
        "min_target_tokens": min_target_tokens,
        "max_target_tokens": max_target_tokens,
        "source_data_sha256": sha256_file(data_path),
        "config_sha256": sha256_file(config_path),
        "section_nonempty_counts": sections,
        "length_bins": bin_summaries,
        "sample_ids": sample_ids,
    }
    write_json_atomic(output_path, manifest, args.force)
    console_summary = {key: value for key, value in manifest.items() if key != "sample_ids"}
    console_summary["sample_ids_preview"] = sample_ids[:5]
    print(json.dumps(console_summary, ensure_ascii=False, indent=2))
    print(f"manifest={output_path}")
    print("PILOT_MANIFEST_OK")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exception:
        print(f"PILOT_MANIFEST_FAILED: {type(exception).__name__}: {exception}", file=sys.stderr)
        raise
