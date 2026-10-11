#!/usr/bin/env python3
"""Prepare derived compatibility files and cached V3 outputs for the V2 nightly benchmark.

The frozen benchmark itself is read-only. Everything produced by this helper lives under
training/tasks/resume_jd_scoring/reports/matching_benchmark_v2/nightly_*.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_compat(args: argparse.Namespace) -> None:
    source = args.benchmark.resolve()
    output = args.output.resolve()
    pairs = jsonl(source / "public_inputs/pairs.jsonl")
    labels = {row["pair_id"]: row for row in jsonl(source / "labels_private/pair_labels.jsonl")}
    if len(pairs) != 300 or len(labels) != 300:
        raise RuntimeError("Benchmark V2 must contain exactly 300 pairs")
    output.mkdir(parents=True, exist_ok=True)
    for name, target in (("jds", source / "assets/jds"), ("resumes", source / "assets/resumes")):
        link = output / name
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise RuntimeError(f"unexpected symlink target: {link}")
        elif link.exists():
            raise RuntimeError(f"derived compatibility path already exists and is not a symlink: {link}")
        else:
            os.symlink(target, link, target_is_directory=True)

    unique: dict[str, dict[str, Any]] = {}
    jd_rows: dict[str, dict[str, str]] = {}
    pair_rows: list[dict[str, str]] = []
    label_rows: list[dict[str, str]] = []
    for row in pairs:
        resume_id, jd_id, pair_id = row["resume_id"], row["jd_id"], row["pair_id"]
        assets = row["assets"]
        unique[resume_id] = {
            "resume_id": resume_id,
            "image_path_or_pattern": assets["resume_image"].replace("assets/", ""),
            "raw_text_file": assets["resume_raw_text"].replace("assets/", ""),
            "gt_json_file": assets["resume_json"].replace("assets/", ""),
        }
        jd_rows[jd_id] = {"jd_id": jd_id, "source_file": assets["jd_text"].replace("assets/", "")}
        pair_rows.append({"pair_id": pair_id, "jd_id": jd_id, "resume_id": resume_id})
        label_rows.append({
            "pair_id": pair_id, "jd_id": jd_id, "resume_id": resume_id,
            "match_level": str(labels[pair_id]["derived"]["predicted_grade"]),
        })
    if len(unique) != 300 or len(jd_rows) != 20:
        raise RuntimeError("Expected 300 unique resumes and 20 JDs")
    write_csv(output / "manifests/resume_manifest.csv", list(next(iter(unique.values())).keys()), list(unique.values()))
    write_csv(output / "manifests/jd_manifest.csv", ["jd_id", "source_file"], list(jd_rows.values()))
    write_csv(output / "manifests/pair_manifest.csv", ["pair_id", "jd_id", "resume_id"], pair_rows)
    write_csv(output / "labels/matching_labels.csv", ["pair_id", "jd_id", "resume_id", "match_level"], label_rows)
    print(f"V2_COMPAT_OK output={output}")


def build_seed(args: argparse.Namespace) -> None:
    benchmark = args.benchmark.resolve()
    predictions = jsonl(args.predictions.resolve())
    by_resume = {str(row.get("resume_id")): row for row in predictions}
    if len(predictions) != 300 or len(by_resume) != 300:
        raise RuntimeError("V3 predictions must contain 300 unique resume IDs")
    image_dir = benchmark / "assets/resumes/images"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for resume_id in sorted(by_resume):
            row = by_resume[resume_id]
            payload = {
                "resume_id": resume_id,
                "image_path": str((image_dir / f"{resume_id}.png").resolve()),
                "raw_output": row.get("raw_output") or "",
                "latency_seconds": row.get("latency_seconds") or 0,
            }
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    reduced = {"base_model": summary["base_model"], "adapter_dir": summary["adapter_dir"]}
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(reduced, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"V3_SEED_OK output={args.output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    compat = sub.add_parser("compat")
    compat.add_argument("--benchmark", type=Path, required=True)
    compat.add_argument("--output", type=Path, required=True)
    compat.set_defaults(func=prepare_compat)
    seed = sub.add_parser("seed")
    seed.add_argument("--benchmark", type=Path, required=True)
    seed.add_argument("--predictions", type=Path, required=True)
    seed.add_argument("--summary", type=Path, required=True)
    seed.add_argument("--output", type=Path, required=True)
    seed.add_argument("--output-summary", type=Path, required=True)
    seed.set_defaults(func=build_seed)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
