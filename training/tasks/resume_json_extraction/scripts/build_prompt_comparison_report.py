#!/usr/bin/env python3
"""Build a reproducible, human-readable comparison of two saved evaluation runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from metrics import normalize_parsed_resume, parse_prediction


TASK_ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"expected object at {path}:{line_number}")
            rows.append(value)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prediction_view(record: dict[str, Any]) -> dict[str, Any]:
    parsed = parse_prediction(str(record.get("raw_output") or ""))
    normalized = normalize_parsed_resume(parsed.value)
    return {
        "json_parse_ok": parsed.json_parse_ok,
        "raw_schema_valid": parsed.schema_valid,
        "safe_schema_valid": normalized.value is not None,
        "education": (
            normalized.value["education"] if normalized.value is not None else None
        ),
        "normalization_actions": normalized.actions,
        "generation_stop_reason": record.get("generation_stop_reason"),
        "output_tokens": record.get("output_tokens"),
    }


def json_block(value: Any) -> str:
    return "```json\n" + json.dumps(value, ensure_ascii=False, indent=2) + "\n```"


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-run", type=Path, required=True)
    parser.add_argument("--new-run", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument(
        "--prepared-data-dir", type=Path, default=TASK_ROOT / "prepared_data"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    old_path = args.old_run.resolve() / "predictions.jsonl"
    new_path = args.new_run.resolve() / "predictions.jsonl"
    prepared_path = args.prepared_data_dir.resolve() / f"{args.split}.jsonl"
    old_rows = read_jsonl(old_path)
    new_rows = read_jsonl(new_path)
    gold_rows = read_jsonl(prepared_path)
    old_by_id = {str(row.get("sample_id")): row for row in old_rows}
    new_by_id = {str(row.get("sample_id")): row for row in new_rows}
    gold_by_id = {str(row.get("sample_id")): row for row in gold_rows}
    if len(old_by_id) != len(old_rows) or len(new_by_id) != len(new_rows):
        raise RuntimeError("duplicate prediction sample IDs")
    if list(old_by_id) != list(new_by_id):
        raise RuntimeError("run sample IDs or order differ; refusing comparison")

    details = []
    rows = []
    for sample_id in old_by_id:
        gold = gold_by_id.get(sample_id)
        if gold is None:
            raise RuntimeError(f"missing gold sample: {sample_id}")
        old = prediction_view(old_by_id[sample_id])
        new = prediction_view(new_by_id[sample_id])
        gold_education = gold["target"]["education"]
        old_exact = old["education"] == gold_education
        new_exact = new["education"] == gold_education
        rows.append(
            "| "
            + " | ".join(
                (
                    sample_id,
                    str(len(gold_education)),
                    "-" if old["education"] is None else str(len(old["education"])),
                    "是" if old_exact else "否",
                    "-" if new["education"] is None else str(len(new["education"])),
                    "是" if new_exact else "否",
                )
            )
            + " |"
        )
        if not (old_exact and new_exact):
            details.extend(
                (
                    f"## {sample_id}",
                    "",
                    f"图片：`{gold.get('image')}`",
                    "",
                    "### 标准 education",
                    "",
                    json_block(gold_education),
                    "",
                    "### 旧短 Prompt（安全规范化后）",
                    "",
                    f"状态：JSON={old['json_parse_ok']}，原始 Schema={old['raw_schema_valid']}，"
                    f"stop={old['generation_stop_reason']}，tokens={old['output_tokens']}，"
                    f"actions={old['normalization_actions']}",
                    "",
                    json_block(old["education"]),
                    "",
                    "### 新显式 Prompt（安全规范化后）",
                    "",
                    f"状态：JSON={new['json_parse_ok']}，原始 Schema={new['raw_schema_valid']}，"
                    f"stop={new['generation_stop_reason']}，tokens={new['output_tokens']}，"
                    f"actions={new['normalization_actions']}",
                    "",
                    json_block(new["education"]),
                    "",
                )
            )

    report = "\n".join(
        (
            "# 固定 20 份 validation：education 输出对照",
            "",
            "> 本报告只读取已保存预测，不加载模型、不使用 GPU。安全规范化只补空字段和删除未知字段，不修复损坏 JSON。",
            "",
            f"- split：`{args.split}`",
            f"- 样本数：{len(old_rows)}",
            f"- 旧预测 SHA256：`{sha256_file(old_path)}`",
            f"- 新预测 SHA256：`{sha256_file(new_path)}`",
            f"- 标准数据 SHA256：`{sha256_file(prepared_path)}`",
            "",
            "| sample_id | 标准条目 | 旧输出条目 | 旧完全一致 | 新输出条目 | 新完全一致 |",
            "|---|---:|---:|---|---:|---|",
            *rows,
            "",
            *details,
        )
    ) + "\n"
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"output already exists: {output}")
    write_text_atomic(output, report)
    print(f"sample_count={len(old_rows)}")
    print(f"detail_sample_count={sum(line.startswith('## ') for line in details)}")
    print(f"output={output}")
    print("PROMPT_COMPARISON_REPORT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
