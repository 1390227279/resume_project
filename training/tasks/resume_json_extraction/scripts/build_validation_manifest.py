#!/usr/bin/env python3
"""Build a deterministic validation manifest using the main training config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_pilot_manifest import (  # noqa: E402
    compact_target,
    load_yaml,
    resolve_task_path,
    sha256_file,
    utc_now,
    write_json_atomic,
)


def validation_dataset_root(paths: dict) -> Path:
    """Resolve validation images independently from a prepared training dataset."""
    return Path(paths.get("validation_dataset_root") or paths["dataset_root"]).resolve()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    paths = config["paths"]
    validation = config["validation"]
    expected_split = str(validation.get("split", "validation"))
    expected_count = int(validation["sample_count"])
    data_path = resolve_task_path(paths["validation_data"])
    output_path = resolve_task_path(paths["validation_sample_ids"])
    dataset_root = validation_dataset_root(paths)
    max_target_tokens = int(config["training"]["max_target_tokens"])

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        Path(paths["base_model"]).resolve(),
        trust_remote_code=True,
        local_files_only=True,
    )

    rows: list[dict] = []
    seen: set[str] = set()
    too_long: list[str] = []
    with data_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "")
            if not sample_id or sample_id in seen:
                raise RuntimeError(f"invalid or duplicate sample_id at line {line_number}")
            if str(row.get("split") or "") != expected_split:
                raise RuntimeError(f"unexpected split at line {line_number}")
            image_path = dataset_root / str(row.get("image") or "")
            if not image_path.is_file():
                raise RuntimeError(f"validation image is missing: {image_path}")
            target_tokens = len(
                tokenizer.encode(compact_target(row), add_special_tokens=False)
            ) + 1
            if target_tokens > max_target_tokens:
                too_long.append(f"{sample_id}:{target_tokens}")
            row["target_tokens"] = target_tokens
            rows.append(row)
            seen.add(sample_id)

    if too_long:
        raise RuntimeError(
            f"validation targets exceed max_target_tokens={max_target_tokens}: {too_long[:10]}"
        )
    if len(rows) != expected_count:
        raise RuntimeError(f"expected {expected_count} validation rows, found {len(rows)}")

    array_sections = ("work", "education", "projects", "skills")
    manifest = {
        "version": 1,
        "experiment_id": str(config["experiment"]["id"]),
        "created_at": utc_now(),
        "split": expected_split,
        "selection_method": "fixed_validation_order",
        "seed": int(config["experiment"].get("seed", 0)),
        "sample_count": len(rows),
        "source_row_count": len(rows),
        "eligible_row_count": len(rows),
        "excluded_too_long": 0,
        "min_target_tokens": 1,
        "max_target_tokens": max_target_tokens,
        "source_data_sha256": sha256_file(data_path),
        "config_sha256": sha256_file(config_path),
        "section_nonempty_counts": {
            name: sum(bool(row["target"].get(name)) for row in rows)
            for name in array_sections
        },
        "sample_ids": [str(row["sample_id"]) for row in rows],
    }
    write_json_atomic(output_path, manifest, args.force)
    summary = {key: value for key, value in manifest.items() if key != "sample_ids"}
    summary["sample_ids_preview"] = manifest["sample_ids"][:5]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"manifest={output_path}")
    print("VALIDATION_MANIFEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
