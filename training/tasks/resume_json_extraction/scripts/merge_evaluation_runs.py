#!/usr/bin/env python3
"""Merge disjoint evaluation shards and recompute one v2 summary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from metrics_v2 import summarize_records_v2  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def atomic_json(path: Path, value: Any) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temp, 0o600)
    os.replace(temp, path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temp, 0o600)
    os.replace(temp, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise RuntimeError(f"output directory is not empty; pass --force: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(output_dir, 0o700)

    rows: list[dict[str, Any]] = []
    sources = []
    adapter_dirs = set()
    base_models = set()
    for raw_dir in args.run_dir:
        run_dir = raw_dir.resolve()
        predictions = run_dir / "predictions.jsonl"
        manifest = json.load((run_dir / "run_manifest.json").open(encoding="utf-8"))
        part_rows = read_jsonl(predictions)
        rows.extend(part_rows)
        adapter_dirs.add(manifest.get("adapter_dir"))
        base_models.add(manifest.get("base_model"))
        sources.append(
            {
                "run_dir": str(run_dir),
                "sample_count": len(part_rows),
                "predictions_sha256": sha256_file(predictions),
                "offset": manifest.get("offset"),
                "limit": manifest.get("limit"),
            }
        )

    ids = [str(row.get("sample_id")) for row in rows]
    if len(rows) != args.expected_count:
        raise RuntimeError(f"expected {args.expected_count} rows, found {len(rows)}")
    if len(set(ids)) != len(ids):
        raise RuntimeError("evaluation shards overlap: duplicate sample IDs found")
    if len(adapter_dirs) != 1 or len(base_models) != 1:
        raise RuntimeError("shards used different base models or adapters")
    rows.sort(key=lambda row: str(row.get("sample_id")))

    predictions_path = output_dir / "predictions.jsonl"
    atomic_jsonl(predictions_path, rows)
    summary = summarize_records_v2(rows)
    summary.update(
        {
            "task_id": "resume_json_extraction_challenge_v1",
            "run_name": args.run_name,
            "split": "challenge",
            "base_model": next(iter(base_models)),
            "adapter_dir": next(iter(adapter_dirs)),
            "metrics_version": "resume_v2_structured_v1",
            "finished_at": utc_now(),
            "merged_from": sources,
        }
    )
    atomic_json(output_dir / "summary.json", summary)
    atomic_json(
        output_dir / "run_manifest.json",
        {
            "run_name": args.run_name,
            "status": "completed",
            "created_at": utc_now(),
            "sample_count": len(rows),
            "source_runs": sources,
            "predictions_sha256": sha256_file(predictions_path),
            "base_model": next(iter(base_models)),
            "adapter_dir": next(iter(adapter_dirs)),
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"output={output_dir}")
    print("EVALUATION_SHARDS_MERGED_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
