#!/usr/bin/env python3
"""Run the frozen 2x2 Qwen input-format/fine-tuning ablation on Benchmark V2."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path("/root/resume")
BENCHMARK = ROOT / "data/matching_benchmark_v2"
SCRIPT = ROOT / "training/tasks/resume_jd_scoring/scripts/qwen_matching_benchmark_v2_eval.py"
MODEL = ROOT / "models/qwen-7b-chat"
ADAPTER = ROOT / (
    "training/tasks/resume_jd_scoring/runs/"
    "qwen_matching_v3_2500_continue_epoch2_v1_20261009_113224/best_adapter"
)
OUT = ROOT / (
    "training/tasks/resume_jd_scoring/reports/matching_benchmark_v2/"
    "qwen_input_ablation_v1"
)
JSON_COMPARISON = ROOT / (
    "training/tasks/resume_jd_scoring/reports/matching_benchmark_v2/"
    "qwen_v3_2500_final/final_comparison.json"
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_raw_text_inputs(path: Path) -> None:
    public_inputs = load_jsonl(BENCHMARK / "public_inputs/pairs.jsonl")
    resume_ids = sorted({str(row["resume_id"]) for row in public_inputs})
    if len(resume_ids) != 300:
        raise RuntimeError(f"expected 300 unique resumes, got {len(resume_ids)}")
    rows = []
    for resume_id in resume_ids:
        raw_path = BENCHMARK / "assets/resumes/raw_text" / f"{resume_id}.txt"
        raw_text = raw_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            raise RuntimeError(f"empty benchmark raw text: {raw_path}")
        rows.append({
            "resume_id": resume_id,
            "raw_text": raw_text,
            "selected_source": "benchmark_gt_raw_text",
        })
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)
    print(f"GT_RAW_TEXT_INPUTS_OK rows={len(rows)} output={path}", flush=True)


def run(*arguments: str) -> None:
    command = [sys.executable, str(SCRIPT), *arguments]
    print("RUN " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def row(label: str, representation: str, tuned: bool, model: dict) -> dict:
    ranking = model["macro"]["score_ranking"]
    return {
        "condition": label,
        "resume_representation": representation,
        "qwen_fine_tuned": tuned,
        "ndcg_at_5": ranking["ndcg_at_5"],
        "spearman": ranking["spearman"],
        "pairwise_accuracy": ranking["pairwise_accuracy"],
        "json_parse_rate": model["json_parse_rate"],
        "schema_valid_rate": model["schema_valid_rate"],
        "score_available_rate": model["score_available_rate"],
    }


def delta(after: dict, before: dict) -> dict:
    keys = ("ndcg_at_5", "spearman", "pairwise_accuracy")
    return {key: after[key] - before[key] for key in keys}


def build_combined(raw_report: Path, json_report: Path, output_json: Path, output_md: Path) -> None:
    raw = json.loads(raw_report.read_text(encoding="utf-8"))["models"]
    structured = json.loads(json_report.read_text(encoding="utf-8"))["models"]
    rows = [
        row("GT Raw Text + Base Qwen", "gt_raw_text", False, raw["raw_text_base"]),
        row("GT Raw Text + Fine-tuned Qwen", "gt_raw_text", True, raw["raw_text_fine_tuned"]),
        row("GT JSON + Base Qwen", "gt_json", False, structured["base"]),
        row("GT JSON + Fine-tuned Qwen", "gt_json", True, structured["lora_v3_2500"]),
    ]
    by_name = {item["condition"]: item for item in rows}
    report = {
        "experiment": "qwen_input_representation_x_fine_tuning_2x2_ablation",
        "benchmark": "matching_benchmark_v2",
        "pair_count": 300,
        "jd_count": 20,
        "controlled_variables": [
            "same 300 JD-resume pairs",
            "same labels and ranking metrics",
            "same Qwen base model and decoding settings",
            "labels are never sent to the model",
        ],
        "conditions": rows,
        "effects": {
            "fine_tuning_effect_with_raw_text": delta(
                by_name["GT Raw Text + Fine-tuned Qwen"], by_name["GT Raw Text + Base Qwen"]
            ),
            "fine_tuning_effect_with_json": delta(
                by_name["GT JSON + Fine-tuned Qwen"], by_name["GT JSON + Base Qwen"]
            ),
            "json_representation_effect_with_base_qwen": delta(
                by_name["GT JSON + Base Qwen"], by_name["GT Raw Text + Base Qwen"]
            ),
            "json_representation_effect_with_fine_tuned_qwen": delta(
                by_name["GT JSON + Fine-tuned Qwen"], by_name["GT Raw Text + Fine-tuned Qwen"]
            ),
        },
        "interpretation_guardrail": (
            "The fine-tuned adapter was trained primarily on structured JSON. Raw Text + Fine-tuned Qwen "
            "therefore also measures cross-format generalization and must not be interpreted alone as a "
            "fair estimate of a separately raw-text-trained adapter."
        ),
        "source_reports": {"raw_text": str(raw_report), "json": str(json_report)},
    }
    write_json(output_json, report)
    lines = [
        "# Qwen 输入形式 × 微调 2×2 消融实验",
        "",
        "固定 Benchmark V2 的 300 个配对，仅改变简历输入形式与 Qwen 是否加载微调 Adapter。",
        "",
        "| 条件 | NDCG@5 | Spearman | Pairwise Accuracy | 输出 Schema 合格率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in rows:
        lines.append(
            f"| {item['condition']} | {item['ndcg_at_5']:.2%} | {item['spearman']:.2%} | "
            f"{item['pairwise_accuracy']:.2%} | {item['schema_valid_rate']:.2%} |"
        )
    lines += ["", "## 单变量效应", ""]
    names = {
        "fine_tuning_effect_with_raw_text": "Raw Text 条件下的微调增益",
        "fine_tuning_effect_with_json": "JSON 条件下的微调增益",
        "json_representation_effect_with_base_qwen": "基础 Qwen 条件下的 JSON 表征增益",
        "json_representation_effect_with_fine_tuned_qwen": "微调 Qwen 条件下的 JSON 表征增益",
    }
    for key, values in report["effects"].items():
        lines.append(
            f"- {names[key]}：NDCG@5 {values['ndcg_at_5']:+.2%}，"
            f"Spearman {values['spearman']:+.2%}，Pairwise {values['pairwise_accuracy']:+.2%}。"
        )
    lines += [
        "",
        "说明：微调 Adapter 主要使用结构化 JSON 训练，因此 Raw Text + 微调 Qwen 还包含跨格式泛化因素。",
    ]
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"QWEN_2X2_REPORT_OK json={output_json} markdown={output_md}", flush=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    raw_inputs = OUT / "gt_raw_text_inputs.jsonl"
    base_predictions = OUT / "base_raw_text_predictions.jsonl"
    adapter_predictions = OUT / "adapter_raw_text_predictions.jsonl"
    raw_comparison = OUT / "raw_text_comparison.json"
    prepare_raw_text_inputs(raw_inputs)
    run(
        "infer", "--benchmark", str(BENCHMARK), "--model", str(MODEL),
        "--external-resumes", str(raw_inputs), "--device", "1", "--output", str(base_predictions),
    )
    run(
        "infer", "--benchmark", str(BENCHMARK), "--model", str(MODEL), "--adapter", str(ADAPTER),
        "--external-resumes", str(raw_inputs), "--device", "1", "--output", str(adapter_predictions),
    )
    run(
        "score", "--benchmark", str(BENCHMARK),
        "--prediction", f"raw_text_base={base_predictions}",
        "--prediction", f"raw_text_fine_tuned={adapter_predictions}",
        "--output", str(raw_comparison),
    )
    build_combined(
        raw_comparison,
        JSON_COMPARISON,
        OUT / "qwen_input_ablation_2x2.json",
        OUT / "qwen_input_ablation_2x2.md",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
