#!/usr/bin/env python3
"""Evaluate one complete-chain condition and assemble the comparison table."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

DIMENSIONS = ("technical", "experience", "education", "communication", "leadership", "stability")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--previous-comparison", type=Path, required=True)
    args = p.parse_args()
    out = args.run_dir.resolve()
    artifacts = [out / name for name in ("system_order_predictions.csv", "ranking.json", "comparison.json", "comparison.md")]
    if any(path.exists() for path in artifacts):
        raise RuntimeError("Final outputs already exist")
    pairs = read_csv(args.benchmark_root / "manifests/pair_manifest.csv")
    scored = {}
    for line in (out / "qwen_predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["pair_id"] in scored:
                raise RuntimeError("Duplicate scored pair")
            scored[row["pair_id"]] = row
    if set(scored) != {r["pair_id"] for r in pairs}:
        raise RuntimeError("Scoring must finish all expected pairs before finalization")
    weights = {}
    for dimension in DIMENSIONS:
        try:
            value = float(os.getenv(f"RESUME_RADAR_WEIGHT_{dimension.upper()}", "1"))
        except ValueError:
            value = 1.0
        weights[dimension] = value if value >= 0 else 0.0
    if not any(weights.values()):
        weights = {dimension: 1.0 for dimension in DIMENSIONS}
    ranking_keys = {}
    by_jd = defaultdict(set)
    for pair in pairs:
        prediction = scored[pair["pair_id"]]
        if (prediction["jd_id"], prediction["resume_id"]) != (pair["jd_id"], pair["resume_id"]):
            raise RuntimeError("Prediction identity differs from pair manifest")
        if prediction.get("overall_score") is None or prediction.get("error"):
            continue
        evaluation = prediction["parsed_response"].get("ai_evaluation", prediction["parsed_response"])
        radar = evaluation["radar_dimensions"]
        vector = tuple(int(radar[dimension]) for dimension in DIMENSIONS)
        weighted = sum(weights[d] * radar[d] for d in DIMENSIONS) / sum(weights.values())
        key = (float(prediction["overall_score"]), weighted, *vector)
        ranking_keys[pair["pair_id"]] = key
        by_jd[pair["jd_id"]].add(key)
    rank_maps = {jd: {key: index for index, key in enumerate(sorted(keys), 1)} for jd, keys in by_jd.items()}
    with artifacts[0].open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("pair_id", "jd_id", "resume_id", "model_score", "overall_score", "status", "input_source"))
        writer.writeheader()
        for pair in pairs:
            prediction = scored[pair["pair_id"]]
            key = ranking_keys.get(pair["pair_id"])
            writer.writerow({
                **{field: pair[field] for field in ("pair_id", "jd_id", "resume_id")},
                "model_score": rank_maps[pair["jd_id"]][key] if key else "",
                "overall_score": prediction.get("overall_score") if key else "",
                "status": "ok" if key else (prediction.get("error") or "failed"),
                "input_source": prediction.get("input_source"),
            })
    with (out / "ranking.log").open("w", encoding="utf-8") as log:
        subprocess.run([
            sys.executable, str(Path(__file__).parent / "evaluate_ranking.py"),
            "--benchmark-root", str(args.benchmark_root.resolve()),
            "--predictions", str(artifacts[0]), "--output", str(artifacts[1]),
            "--condition", "v3_complete_chain_qwen",
        ], check=True, stdout=log, stderr=subprocess.STDOUT)
    report = json.loads(artifacts[1].read_text(encoding="utf-8"))
    old = json.loads(args.previous_comparison.read_text(encoding="utf-8"))
    results = [row for row in old["results"] if not row["id"].startswith("v3_")]
    metrics = dict(report["macro"]["ndcg"])
    metrics.update({key: report["macro"][key] for key in ("spearman", "pairwise_accuracy")})
    results.append({
        "id": "v3_complete_chain_qwen", "input_source": "V3 JSON or generated OCR fallback text",
        "ocr": "DeepSeek-OCR + frozen V3 LoRA", "ranker": "Qwen-7B with six-dimension tie-break",
        "sample_count": len(ranking_keys), "metrics": metrics, "source_file": str(artifacts[1]),
    })
    extraction = json.loads((out / "v3_extraction_summary.json").read_text(encoding="utf-8"))
    source_files = [out / "qwen_predictions.jsonl", out / "v3_extraction.jsonl", args.previous_comparison.resolve()]
    final = {
        "report_version": "v5_complete_chain", "sample_count": len(pairs), "jd_count": report["jd_count"],
        "results": results, "extraction_chain": extraction,
        "qwen_failures": dict(Counter(row.get("error") for row in scored.values() if row.get("error"))),
        "ranking_policy": {
            "primary": "overall_score", "secondary": "weighted_six_dimensions", "third": list(DIMENSIONS),
            "weights": weights,
            "model_score_csv": "Per-JD ordinal surrogate of the lexicographic Qwen key; overall_score retained separately.",
            "identical_qwen_keys": "Remain ties; resume ID is only a display tie-break, not model evidence.",
        },
        "scope_notes": [
            "Fixed candidates per JD; this benchmark does not evaluate Stage1 recall.",
            "GT JSON and GT raw text are not used as fallback inputs for this condition.",
            "Prior control results reused; the complete condition changes recovery, input prompt and tie-break together.",
            "Do not attribute its full metric delta solely to JSON normalization.",
            "Grade thresholds remain uncalibrated; only ranking metrics are reported.",
        ],
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
    }
    with artifacts[2].open("x", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    lines = ["# 英文简历岗位匹配基线汇总：V3 完整容错链路", "", "10 个 JD、69 份简历、150 条配对。", "",
             "| 实验 | NDCG@3 | NDCG@5 | NDCG@10 | Spearman | Pairwise Accuracy | 有效分数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in results:
        m = row["metrics"]
        values = [m[key] for key in ("ndcg@3", "ndcg@5", "ndcg@10", "spearman", "pairwise_accuracy")]
        lines.append("| " + row["id"] + " | " + " | ".join(f"{v:.4f}" if v is not None else "N/A" for v in values) + f" | {row['sample_count']} |")
    lines += ["", "## 完整容错链路", "", "V3 首次输出 → 末尾修复/安全规范化 → 短 Prompt 重试 → 模型识别原文 → Qwen。", "",
              "各输入来源：`" + json.dumps(extraction["source_counts"], ensure_ascii=False) + "`。", "",
              "排序：overall_score 优先，其次六维加权分数，再比较六维向量。六维权重：`" + json.dumps(weights) + "`。", "",
              "同一组 Qwen 评分完全一致时，评价保留并列；简历编号仅用于展示排序。", "",
              "本次同时启用容错、输入 Prompt 与六维并列处理，不能把指标变化全部归因于 JSON 修复。", "",
              "候选集合固定，此实验不评价 Stage1 召回。原有 V3 严格/安全规范化结果作为历史记录保留，正式表格仅列完整容错链路。", "",
              "详细结果：`ranking.json`（包括逐 JD 指标）、`qwen_predictions.jsonl`、`v3_extraction.jsonl`、`comparison.json`。"]
    with artifacts[3].open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps({"valid_scores": len(ranking_keys), "metrics": metrics}, indent=2))
    print(f"table={artifacts[3]}")
    print("V3_COMPLETE_BENCHMARK_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
