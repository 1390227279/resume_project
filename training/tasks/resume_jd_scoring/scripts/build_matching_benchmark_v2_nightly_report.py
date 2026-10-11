#!/usr/bin/env python3
"""Collect all successful nightly phases into one JSON and Markdown index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def metric_row(name: str, report: Any) -> dict[str, Any]:
    if not report:
        return {"condition": name, "status": "missing"}
    macro = report.get("macro") or report
    ndcg = macro.get("ndcg") or {}
    return {
        "condition": name,
        "status": "ok",
        "ndcg@5": ndcg.get("ndcg@5") or macro.get("ndcg@5") or macro.get("ndcg_at_5"),
        "spearman": macro.get("spearman"),
        "pairwise_accuracy": macro.get("pairwise_accuracy"),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nightly-root", type=Path, required=True)
    p.add_argument("--zero-summary", type=Path, required=True)
    p.add_argument("--v3-summary", type=Path, required=True)
    p.add_argument("--qwen-ablation", type=Path, required=True)
    p.add_argument("--full-chain-ranking", type=Path, required=True)
    p.add_argument("--ranking", action="append", default=[], help="name=path")
    args = p.parse_args()
    root = args.nightly_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    zero, v3 = read(args.zero_summary), read(args.v3_summary)
    qwen = read(args.qwen_ablation)
    full = read(args.full_chain_ranking)
    rankings = []
    for spec in args.ranking:
        name, path = spec.split("=", 1)
        rankings.append(metric_row(name, read(Path(path))))
    if full:
        model = next(iter((full.get("models") or {}).values()), {})
        rankings.insert(0, metric_row("V3完整容错链路 + 微调Qwen", (model.get("macro") or {}).get("score_ranking")))
    report = {
        "nightly_root": str(root),
        "experiment_1_ocr": {
            "zero_shot": zero,
            "v3_lora": v3,
        },
        "experiment_2_qwen_ablation_existing": qwen,
        "experiment_3_ranking": rankings,
        "notes": [
            "实验一与实验三均使用重新设计并冻结的同一批300张简历图片。",
            "实验二与图片无关，引用已完成的Benchmark V2基座Qwen/微调Qwen结果，未浪费GPU重复运行。",
            "完整链路不向模型泄漏GT JSON或GT raw text；失败样本仅使用从图片重新得到的OCR原文兜底。",
        ],
    }
    (root / "final_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    def pct(value: Any) -> str:
        return "—" if value is None else f"{float(value) * 100:.2f}%"
    lines = ["# Matching Benchmark V2 夜间基线实验", "", "## 实验一：OCR结构化提取", "",
             "| 路线 | JSON解析率 | Schema合格率 | 完全成功率 | 截断率 |", "|---|---:|---:|---:|---:|"]
    for name, data in (("零微调 DeepSeek-OCR", zero), ("V3 LoRA", v3)):
        if data:
            lines.append(f"| {name} | {pct(data.get('json_parse_rate'))} | {pct(data.get('schema_valid_rate'))} | {pct(data.get('complete_success_rate'))} | {pct(data.get('truncation_rate'))} |")
        else:
            lines.append(f"| {name} | 失败/缺失 | — | — | — |")
    lines += ["", "## 实验二：Qwen评分微调（引用已完成结果）", "",
              "详见 `qwen_v3_2500_final/final_comparison.json`。", "",
              "## 实验三：端到端与传统基线", "",
              "| 路线 | NDCG@5 | Spearman | Pairwise Accuracy | 状态 |", "|---|---:|---:|---:|---|"]
    for row in rankings:
        lines.append(f"| {row['condition']} | {pct(row.get('ndcg@5'))} | {pct(row.get('spearman'))} | {pct(row.get('pairwise_accuracy'))} | {row.get('status','')} |")
    lines += ["", "## 说明", "", *[f"- {note}" for note in report["notes"]], ""]
    (root / "final_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"NIGHTLY_REPORT_OK json={root/'final_report.json'} markdown={root/'final_report.md'}")


if __name__ == "__main__":
    main()
