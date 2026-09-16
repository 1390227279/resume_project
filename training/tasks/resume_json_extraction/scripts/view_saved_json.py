#!/usr/bin/env python3
"""Pretty-print one sample from saved evaluation results without loading a model."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from metrics import normalize_parsed_resume, parse_prediction


TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = (
    (
        "旧版短 Prompt",
        TASK_ROOT / "runs" / "pilot512_1024_v1_epoch2_validation20",
    ),
    (
        "新版显式 Schema Prompt",
        TASK_ROOT / "runs" / "pilot512_schema_prompt_epoch2_validation20_v1",
    ),
)


@dataclass(frozen=True)
class RunSpec:
    label: str
    directory: Path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"{path}:{line_number} 不是 JSON 对象")
            rows.append(value)
    return rows


def canonical_sample_id(query: str) -> str:
    value = query.strip()
    if re.fullmatch(r"\d+", value):
        return f"OCRJSON_deepseek_resume_{int(value):04d}"
    if re.fullmatch(r"deepseek_resume_\d+", value):
        return f"OCRJSON_{value}"
    return value


def find_unique(rows: Iterable[dict[str, Any]], sample_id: str, source: Path) -> dict[str, Any]:
    matches = [row for row in rows if str(row.get("sample_id")) == sample_id]
    if not matches:
        raise RuntimeError(f"在 {source} 中找不到样本 {sample_id}")
    if len(matches) > 1:
        raise RuntimeError(f"在 {source} 中发现重复样本 {sample_id}")
    return matches[0]


def parse_run_spec(value: str) -> RunSpec:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--run 必须写成 名称=运行目录")
    label, directory = value.split("=", 1)
    if not label.strip() or not directory.strip():
        raise argparse.ArgumentTypeError("--run 的名称和运行目录都不能为空")
    return RunSpec(label.strip(), Path(directory).expanduser())


def pretty_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def prediction_section(label: str, record: dict[str, Any]) -> list[str]:
    raw_output = str(record.get("raw_output") or "")
    parsed = parse_prediction(raw_output)
    normalized = normalize_parsed_resume(parsed.value)
    lines = [
        f"## {label}",
        "",
        (
            f"状态：JSON={'通过' if parsed.json_parse_ok else '失败'}；"
            f"原始 Schema={'通过' if parsed.schema_valid else '失败'}；"
            f"停止原因={record.get('generation_stop_reason')}；"
            f"输出 tokens={record.get('output_tokens')}；"
            f"错误={parsed.error or '无'}"
        ),
        "",
        "### 原始模型输出（格式化后）",
        "",
    ]
    if parsed.value is None:
        lines.extend(("```text", raw_output or "<空输出>", "```"))
    else:
        lines.extend(("```json", pretty_json(parsed.value), "```"))

    lines.extend(("", "### 安全规范化结果", ""))
    if normalized.value is None:
        lines.extend(("无法规范化：原始输出不是可解析的 JSON 对象。", ""))
    else:
        lines.extend(
            (
                f"规范化动作：`{pretty_json(normalized.actions)}`",
                "",
                "```json",
                pretty_json(normalized.value),
                "```",
                "",
            )
        )
    return lines


def build_comparison(
    sample_query: str,
    run_specs: Iterable[RunSpec] | None = None,
    prepared_data: Path | None = None,
) -> str:
    """Return a Markdown comparison for one saved sample; safe for other scripts to call."""
    sample_id = canonical_sample_id(sample_query)
    prepared_path = (prepared_data or TASK_ROOT / "prepared_data" / "validation.jsonl").resolve()
    gold = find_unique(read_jsonl(prepared_path), sample_id, prepared_path)
    specs = list(run_specs or (RunSpec(label, path) for label, path in DEFAULT_RUNS))

    lines = [
        f"# 样本 JSON 对比：{sample_id}",
        "",
        "> 只读取已经保存的结果，不加载模型、不占用 GPU、不修改任何训练文件。",
        "",
        f"- 数据划分：`{gold.get('split')}`",
        f"- 图片：`{gold.get('image')}`",
        "",
        "## 标准答案（Gold JSON）",
        "",
        "```json",
        pretty_json(gold.get("target")),
        "```",
        "",
    ]

    for spec in specs:
        prediction_path = spec.directory.resolve() / "predictions.jsonl"
        record = find_unique(read_jsonl(prediction_path), sample_id, prediction_path)
        lines.extend(prediction_section(spec.label, record))
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="按图片编号查看已保存的标准 JSON 与模型 JSON（不调用模型）"
    )
    parser.add_argument("sample", help="例如 0041、41 或 OCRJSON_deepseek_resume_0041")
    parser.add_argument(
        "--run",
        action="append",
        type=parse_run_spec,
        help="自定义结果，格式：名称=运行目录；可重复传入",
    )
    parser.add_argument(
        "--prepared-data",
        type=Path,
        default=TASK_ROOT / "prepared_data" / "validation.jsonl",
        help="标准答案 JSONL，默认使用 validation.jsonl",
    )
    parser.add_argument("--output", type=Path, help="另存为 Markdown；不传则打印到终端")
    args = parser.parse_args()

    report = build_comparison(args.sample, args.run, args.prepared_data)
    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
        print(f"报告已保存：{output}")
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
