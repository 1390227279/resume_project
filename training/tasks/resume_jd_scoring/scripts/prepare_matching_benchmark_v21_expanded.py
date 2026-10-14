#!/usr/bin/env python3
"""Prepare immutable derived inputs for Benchmark V2.1 Expanded500.

The source Core300 and New200 benchmarks are never modified.  This helper
builds symlink-based compatibility trees, OCR evaluation JSONL, and safe
merges of resumable prediction files under an experiment output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import yaml


PROMPT = """Extract only facts visible in this resume image.
Return exactly one JSON object with the required schema.
Use empty strings or empty arrays for missing facts.
Never guess, explain, score, or return Markdown fences."""


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def safe_symlink(link: Path, target: Path) -> None:
    target = target.resolve()
    if not target.is_file():
        raise RuntimeError(f"source asset is missing: {target}")
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != target:
            raise RuntimeError(f"unexpected symlink target: {link}")
        return
    if link.exists():
        raise RuntimeError(f"derived asset exists and is not a symlink: {link}")
    os.symlink(target, link)


def validate_pair_sets(inputs: list[dict], labels: list[dict], expected: int) -> None:
    input_ids = [str(row.get("pair_id")) for row in inputs]
    label_ids = [str(row.get("pair_id")) for row in labels]
    if len(inputs) != expected or len(labels) != expected:
        raise RuntimeError(f"expected {expected} inputs/labels, got {len(inputs)}/{len(labels)}")
    if len(set(input_ids)) != expected or set(input_ids) != set(label_ids):
        raise RuntimeError("duplicate or mismatched pair IDs")


def materialize_compat(
    roots: list[Path], inputs: list[dict], labels: list[dict], output: Path, expected_resumes: int
) -> None:
    label_map = {str(row["pair_id"]): row for row in labels}
    resumes: dict[str, dict[str, str]] = {}
    jds: dict[str, dict[str, str]] = {}
    pair_rows: list[dict[str, str]] = []
    label_rows: list[dict[str, str]] = []
    for row in inputs:
        pair_id, jd_id, resume_id = str(row["pair_id"]), str(row["jd_id"]), str(row["resume_id"])
        assets = row["assets"]
        mapping = {
            "image_path_or_pattern": ("images", assets["resume_image"]),
            "raw_text_file": ("raw_text", assets["resume_raw_text"]),
            "gt_json_file": ("gt_json", assets["resume_json"]),
        }
        resume_row = {"resume_id": resume_id}
        for field, (folder, relative) in mapping.items():
            source = next((root / relative for root in roots if (root / relative).is_file()), None)
            if source is None:
                raise RuntimeError(f"asset not found in source benchmarks: {relative}")
            derived = output / "resumes" / folder / source.name
            safe_symlink(derived, source)
            resume_row[field] = str(derived.relative_to(output)).replace("\\", "/")
        resumes[resume_id] = resume_row
        jd_source = next((root / assets["jd_text"] for root in roots if (root / assets["jd_text"]).is_file()), None)
        if jd_source is None:
            raise RuntimeError(f"JD asset not found in source benchmarks: {assets['jd_text']}")
        jd_derived = output / "jds" / jd_source.name
        safe_symlink(jd_derived, jd_source)
        jds[jd_id] = {"jd_id": jd_id, "source_file": str(jd_derived.relative_to(output)).replace("\\", "/")}
        pair_rows.append({"pair_id": pair_id, "jd_id": jd_id, "resume_id": resume_id})
        label_rows.append({
            "pair_id": pair_id,
            "jd_id": jd_id,
            "resume_id": resume_id,
            "match_level": str(label_map[pair_id]["derived"]["predicted_grade"]),
            "overall_score": str(label_map[pair_id]["target"]["ai_evaluation"]["overall_score"]),
        })
    if len(resumes) != expected_resumes or len(jds) != 20:
        raise RuntimeError(f"compatibility tree expected {expected_resumes} resumes and 20 JDs")
    write_csv(output / "manifests/resume_manifest.csv", list(next(iter(resumes.values())).keys()), list(resumes.values()))
    write_csv(output / "manifests/jd_manifest.csv", ["jd_id", "source_file"], list(jds.values()))
    write_csv(output / "manifests/pair_manifest.csv", ["pair_id", "jd_id", "resume_id"], pair_rows)
    write_csv(
        output / "labels/matching_labels.csv",
        ["pair_id", "jd_id", "resume_id", "match_level", "overall_score"],
        label_rows,
    )


def prepare(args: argparse.Namespace) -> None:
    core, new, output = args.core.resolve(), args.new.resolve(), args.output.resolve()
    core_inputs = jsonl(core / "public_inputs/pairs.jsonl")
    core_labels = jsonl(core / "labels_private/pair_labels.jsonl")
    new_inputs = jsonl(new / "public_inputs/new_boundary_pairs.jsonl")
    new_labels = jsonl(new / "labels_private/new_boundary_labels.jsonl")
    validate_pair_sets(core_inputs, core_labels, 300)
    validate_pair_sets(new_inputs, new_labels, 200)
    all_inputs, all_labels = core_inputs + new_inputs, core_labels + new_labels
    pair_ids = {str(row["pair_id"]) for row in all_inputs}
    resume_ids = {str(row["resume_id"]) for row in all_inputs}
    if len(pair_ids) != 500 or len(resume_ids) != 500:
        raise RuntimeError("Expanded500 requires 500 unique pair IDs and resume IDs")

    compat = output / "compat_expanded500"
    compat_new = output / "compat_new200"
    materialize_compat([core, new], all_inputs, all_labels, compat, 500)
    materialize_compat([new], new_inputs, new_labels, compat_new, 200)

    prepared_rows = []
    external_gt_raw = []
    for row in all_inputs:
        resume_id = str(row["resume_id"])
        assets = row["assets"]
        source_root = next(
            (root for root in (core, new) if (root / assets["resume_json"]).is_file()), None
        )
        if source_root is None:
            raise RuntimeError(f"resume JSON asset not found: {assets['resume_json']}")
        target = json.loads((source_root / assets["resume_json"]).read_text(encoding="utf-8"))
        if isinstance(target, dict) and isinstance(target.get("target"), dict):
            target = target["target"]
        prepared_rows.append({
            "sample_id": resume_id,
            "resume_id": resume_id,
            "split": "test",
            "image": f"resumes/images/{Path(assets['resume_image']).name}",
            "prompt": PROMPT,
            "target": target,
        })
        raw_text = (source_root / assets["resume_raw_text"]).read_text(encoding="utf-8")
        external_gt_raw.append({
            "resume_id": resume_id,
            "raw_text": raw_text,
            "selected_source": "benchmark_gt_raw_text",
        })
    write_jsonl(output / "prepared_ocr/test.jsonl", prepared_rows)
    write_jsonl(output / "gt_raw_text_expanded500.jsonl", external_gt_raw)

    template = yaml.safe_load(args.ocr_config.read_text(encoding="utf-8"))
    template["task"]["id"] = "matching_benchmark_v2_1_expanded500_ocr_extraction"
    template["paths"]["dataset_root"] = str(compat)
    template["paths"]["prepared_data_dir"] = str(output / "prepared_ocr")
    template["paths"]["runs_dir"] = str(args.ocr_runs.resolve())
    template["dataset"]["expected_unique_counts"] = {"test": 500}
    config_path = output / "ocr_expanded500.yaml"
    config_path.write_text(yaml.safe_dump(template, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(json.dumps({
        "expanded_pairs": 500,
        "expanded_resumes": 500,
        "new_pairs": 200,
        "compat_expanded500": str(compat),
        "compat_new200": str(compat_new),
        "ocr_config": str(config_path),
    }, indent=2))
    print("BENCHMARK_V21_EXPANDED_PREPARE_OK")


def merge(args: argparse.Namespace) -> None:
    rows = jsonl(args.left.resolve()) + jsonl(args.right.resolve())
    keys = [str(row.get(args.key) or "") for row in rows]
    if len(rows) != args.expected or any(not key for key in keys) or len(set(keys)) != args.expected:
        raise RuntimeError(f"merge expected {args.expected} unique {args.key} rows, got {len(rows)}/{len(set(keys))}")
    write_jsonl(args.output.resolve(), rows)
    print(f"MERGE_JSONL_OK rows={len(rows)} output={args.output.resolve()}")


def seed(args: argparse.Namespace) -> None:
    predictions = jsonl(args.predictions.resolve())
    by_resume = {str(row.get("resume_id")): row for row in predictions}
    if len(predictions) != args.expected or len(by_resume) != args.expected:
        raise RuntimeError(f"expected {args.expected} unique OCR predictions")
    compat = args.compat.resolve()
    rows = []
    for resume_id in sorted(by_resume):
        prediction = by_resume[resume_id]
        rows.append({
            "resume_id": resume_id,
            "image_path": str((compat / "resumes/images" / f"{resume_id}.png").resolve()),
            "raw_output": prediction.get("raw_output") or "",
            "latency_seconds": prediction.get("latency_seconds") or 0,
        })
    write_jsonl(args.output.resolve(), rows)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    reduced = {"base_model": summary["base_model"], "adapter_dir": summary["adapter_dir"]}
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(reduced, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"V3_EXPANDED_SEED_OK rows={len(rows)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("prepare")
    command.add_argument("--core", type=Path, required=True)
    command.add_argument("--new", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--ocr-config", type=Path, required=True)
    command.add_argument("--ocr-runs", type=Path, required=True)
    command.set_defaults(func=prepare)
    command = sub.add_parser("merge")
    command.add_argument("--left", type=Path, required=True)
    command.add_argument("--right", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--key", required=True)
    command.add_argument("--expected", type=int, required=True)
    command.set_defaults(func=merge)
    command = sub.add_parser("seed")
    command.add_argument("--predictions", type=Path, required=True)
    command.add_argument("--summary", type=Path, required=True)
    command.add_argument("--compat", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--output-summary", type=Path, required=True)
    command.add_argument("--expected", type=int, default=500)
    command.set_defaults(func=seed)
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
