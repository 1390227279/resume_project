#!/usr/bin/env python3
"""Build a deterministic V3 + V2 replay training JSONL without editing sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


TOP_LEVEL_FIELDS = {"basics", "work", "education", "projects", "skills"}
FORBIDDEN_FIELDS = {"jd", "evaluation", "scores"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compact_target(row: dict[str, Any]) -> str:
    target = row.get("target")
    if not isinstance(target, dict) or set(target) != TOP_LEVEL_FIELDS:
        raise RuntimeError(f"target contract mismatch: {row.get('sample_id')}")
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))


def load_source(source: dict[str, Any]) -> list[dict[str, Any]]:
    name = str(source["name"])
    data_path = Path(source["data"]).resolve()
    dataset_root = Path(source["dataset_root"]).resolve()
    expected_split = str(source.get("split", "train"))
    if "challenge" in str(data_path).lower() or "challenge" in str(dataset_root).lower():
        raise RuntimeError(f"challenge data is forbidden in a training mix: {name}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with data_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "")
            if not sample_id or sample_id in seen:
                raise RuntimeError(f"{name}:{line_number}: invalid or duplicate sample_id")
            if str(row.get("split") or "") != expected_split or expected_split != "train":
                raise RuntimeError(f"{name}:{line_number}: only the train split is allowed")
            if FORBIDDEN_FIELDS & set(row):
                raise RuntimeError(f"{name}:{line_number}: forbidden fields are present")
            metadata = row.get("metadata") or {}
            if metadata.get("allow_training") is False:
                raise RuntimeError(f"{name}:{line_number}: sample disallows training")
            if metadata.get("privacy_level") not in (None, "public_synthetic"):
                raise RuntimeError(f"{name}:{line_number}: unsupported privacy level")
            image = (dataset_root / str(row.get("image") or "")).resolve()
            try:
                image.relative_to(dataset_root)
            except ValueError as exc:
                raise RuntimeError(f"{name}:{line_number}: image escapes dataset root") from exc
            if not image.is_file():
                raise RuntimeError(f"{name}:{line_number}: image is missing: {image}")
            compact_target(row)
            candidate = dict(row)
            candidate["_resolved_image"] = str(image)
            rows.append(candidate)
            seen.add(sample_id)
    if not rows:
        raise RuntimeError(f"source contains no rows: {name}")
    return rows


def allocate_evenly(total: int, bins: int) -> list[int]:
    base, remainder = divmod(total, bins)
    return [base + (1 if index < remainder else 0) for index in range(bins)]


def select_rows(
    rows: list[dict[str, Any]],
    source: dict[str, Any],
    tokenizer: Any,
    seed: int,
) -> list[dict[str, Any]]:
    count = int(source["sample_count"])
    method = str(source.get("selection", "all"))
    if count <= 0 or count > len(rows):
        raise RuntimeError(f"invalid sample_count for source {source['name']}: {count}")
    if method == "all":
        if count != len(rows):
            raise RuntimeError("selection=all requires sample_count to equal the source size")
        selected = list(rows)
    elif method == "target_token_bins":
        bin_count = int(source.get("length_bins", 4))
        if bin_count <= 0 or bin_count > count:
            raise RuntimeError("length_bins must be between 1 and sample_count")
        ordered = []
        for row in rows:
            token_count = len(
                tokenizer.encode(compact_target(row), add_special_tokens=False)
            ) + 1
            ordered.append((token_count, str(row["sample_id"]), row))
        ordered.sort(key=lambda value: (value[0], value[1]))
        selected = []
        for index, requested in enumerate(allocate_evenly(count, bin_count)):
            start = len(ordered) * index // bin_count
            end = len(ordered) * (index + 1) // bin_count
            values = list(ordered[start:end])
            random.Random(seed + index + 1).shuffle(values)
            if len(values) < requested:
                raise RuntimeError(f"length bin {index + 1} is too small")
            selected.extend(value[2] for value in values[:requested])
    else:
        raise RuntimeError(f"unsupported selection method: {method}")
    random.Random(seed).shuffle(selected)
    return selected


def prepared_row(row: dict[str, Any], source_name: str, prompt: str) -> dict[str, Any]:
    value = {key: item for key, item in row.items() if not key.startswith("_")}
    value["image"] = row["_resolved_image"]
    value["prompt"] = prompt
    target_text = compact_target(value)
    value["messages"] = [
        {"role": "user", "content": f"<image>\n{prompt}"},
        {"role": "assistant", "content": target_text},
    ]
    metadata = dict(value.get("metadata") or {})
    metadata["training_mix_source"] = source_name
    value["metadata"] = metadata
    return value


def atomic_write(path: Path, payload: bytes, force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"output already exists; pass --force to replace it: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    mix = config["mix"]
    seed = int(mix["seed"])
    prompt = str(mix["prompt"]).strip()
    if not prompt:
        raise RuntimeError("mix prompt must not be empty")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        Path(mix["base_model"]).resolve(),
        trust_remote_code=True,
        local_files_only=True,
    )
    combined: list[dict[str, Any]] = []
    source_reports = []
    all_ids: set[str] = set()
    for source_index, source in enumerate(mix["sources"]):
        rows = load_source(source)
        selected = select_rows(rows, source, tokenizer, seed + source_index * 1000)
        overlap = all_ids & {str(row["sample_id"]) for row in selected}
        if overlap:
            raise RuntimeError(f"sample IDs overlap across sources: {sorted(overlap)[:10]}")
        all_ids.update(str(row["sample_id"]) for row in selected)
        source_name = str(source["name"])
        combined.extend(prepared_row(row, source_name, prompt) for row in selected)
        source_reports.append(
            {
                "name": source_name,
                "data": str(Path(source["data"]).resolve()),
                "data_sha256": sha256_file(Path(source["data"]).resolve()),
                "source_count": len(rows),
                "selected_count": len(selected),
                "selection": str(source.get("selection", "all")),
                "sample_ids": [str(row["sample_id"]) for row in selected],
            }
        )
    random.Random(seed).shuffle(combined)
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in combined]
    output_data = Path(mix["output_data"]).resolve()
    atomic_write(output_data, ("\n".join(lines) + "\n").encode("utf-8"), args.force)
    report = {
        "version": 1,
        "mix_id": str(mix["id"]),
        "created_at": utc_now(),
        "seed": seed,
        "prompt": prompt,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "output_data": str(output_data),
        "output_data_sha256": sha256_file(output_data),
        "sample_count": len(combined),
        "sources": source_reports,
    }
    output_report = Path(mix["output_report"]).resolve()
    encoded_report = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    atomic_write(output_report, encoded_report, args.force)
    print(json.dumps({key: value for key, value in report.items() if key != "sources"}, indent=2))
    print(f"report={output_report}")
    print("REPLAY_MIX_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
