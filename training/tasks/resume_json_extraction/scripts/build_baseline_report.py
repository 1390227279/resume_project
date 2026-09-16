#!/usr/bin/env python3
"""Build a self-contained offline HTML report from a completed baseline run."""

from __future__ import annotations

import argparse
import base64
import html
import json
import mimetypes
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


TASK_ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pretty(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def escaped(value: Any) -> str:
    return html.escape(pretty(value))


def percent(value: Any) -> str:
    return f"{100 * float(value or 0):.1f}%"


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    manifest = read_json(run_dir / "run_manifest.json")
    summary = read_json(run_dir / "summary.json")
    predictions = read_jsonl(run_dir / "predictions.jsonl")
    if manifest.get("status") != "completed":
        raise RuntimeError(f"run is not complete: {manifest.get('status')}")

    config_path = Path(manifest["config"]).resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    split = str(manifest["split"])
    prepared_path = TASK_ROOT / config["paths"]["prepared_data_dir"] / f"{split}.jsonl"
    targets = {row["sample_id"]: row for row in read_jsonl(prepared_path)}
    dataset_root = Path(config["paths"]["dataset_root"]).resolve()
    prediction_ids = [record["sample_id"] for record in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise RuntimeError("prediction file contains duplicate sample IDs")
    missing = [sample_id for sample_id in prediction_ids if sample_id not in targets]
    if missing:
        raise RuntimeError(f"predictions are missing prepared targets: {missing}")

    cards = []
    for number, prediction in enumerate(predictions, start=1):
        row = targets[prediction["sample_id"]]
        image_path = (dataset_root / row["image"]).resolve()
        if not image_path.is_file():
            raise RuntimeError(f"image does not exist: {image_path}")
        status_class = "ok" if prediction.get("schema_valid") else "warn" if prediction.get("json_parse_ok") else "bad"
        status_text = "Schema 合法" if prediction.get("schema_valid") else "JSON 可解析但 Schema 不合法" if prediction.get("json_parse_ok") else "JSON 不可解析"
        cards.append(
            f"""
            <section class="sample">
              <header><h2>{number}. {html.escape(prediction['sample_id'])}</h2><span class="badge {status_class}">{status_text}</span></header>
              <div class="facts">
                <span>停止：{html.escape(str(prediction.get('generation_stop_reason') or 'unknown'))}</span>
                <span>输出：{prediction.get('output_tokens', 0)} tokens</span>
                <span>耗时：{float(prediction.get('latency_seconds') or 0):.1f}s</span>
                <span>截断：{'是' if prediction.get('truncated') else '否'}</span>
                <span>重复退化：{'是' if prediction.get('repetitive_output') else '否'}</span>
              </div>
              <div class="columns">
                <article><h3>输入简历图片</h3><img src="{image_data_url(image_path)}" alt="{html.escape(prediction['sample_id'])}"></article>
                <article><h3>标准 JSON</h3><pre>{escaped(row['target'])}</pre></article>
                <article><h3>模型原始输出</h3><pre>{escaped(prediction.get('raw_output') or '')}</pre></article>
              </div>
              <details><summary>解析结果与错误信息</summary><pre>{escaped({'parsed_output': prediction.get('parsed_output'), 'error': prediction.get('error'), 'repetition': prediction.get('repetition')})}</pre></details>
            </section>
            """
        )

    generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepSeek-OCR JSON 基线报告</title>
<style>
:root{{--paper:#f5f2ea;--card:#fffdf8;--ink:#17211d;--line:#c9d2cc;--green:#246b55;--orange:#a85a16;--red:#a43b32}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--ink);font-family:Inter,"Microsoft YaHei",sans-serif}}
main{{max-width:1500px;margin:auto;padding:32px}} h1{{margin:0 0 8px}} .subtitle{{color:#53635c}}
.metrics{{display:grid;grid-template-columns:repeat(6,minmax(130px,1fr));gap:12px;margin:24px 0}} .metric,.sample{{background:var(--card);border:1px solid var(--line);border-radius:14px}}
.metric{{padding:16px}} .metric strong{{display:block;font-size:24px;margin-top:6px}} .sample{{padding:20px;margin:20px 0}}
.sample header{{display:flex;gap:12px;justify-content:space-between;align-items:center}} .sample h2{{font-size:18px;margin:0}}
.badge{{padding:6px 10px;border-radius:999px;color:white;font-size:13px}} .ok{{background:var(--green)}} .warn{{background:var(--orange)}} .bad{{background:var(--red)}}
.facts{{display:flex;flex-wrap:wrap;gap:8px 18px;margin:14px 0;color:#53635c;font-size:13px}}
.columns{{display:grid;grid-template-columns:minmax(250px,.8fr) minmax(300px,1fr) minmax(300px,1fr);gap:16px;align-items:start}}
article{{min-width:0}} article h3{{font-size:14px}} img{{display:block;width:100%;max-height:900px;object-fit:contain;background:white;border:1px solid var(--line)}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:900px;overflow:auto;background:#17211d;color:#edf3ef;padding:14px;border-radius:8px;font-size:12px;line-height:1.5}}
details{{margin-top:12px}} @media(max-width:900px){{.metrics{{grid-template-columns:repeat(2,1fr)}}.columns{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>DeepSeek-OCR 结构化 JSON 基线</h1>
<p class="subtitle">版本 {html.escape(str(manifest.get('frozen_baseline_version') or 'unfrozen'))} · {len(predictions)} 份固定 {html.escape(split)} 样本 · 生成于 {generated_at}</p>
<div class="metrics">
 <div class="metric">JSON 可解析率<strong>{percent(summary.get('json_parse_rate'))}</strong></div>
 <div class="metric">Schema 合法率<strong>{percent(summary.get('schema_valid_rate'))}</strong></div>
 <div class="metric">空输出率<strong>{percent(summary.get('empty_output_rate'))}</strong></div>
 <div class="metric">截断率<strong>{percent(summary.get('truncation_rate'))}</strong></div>
 <div class="metric">重复退化率<strong>{percent(summary.get('repetitive_output_rate'))}</strong></div>
 <div class="metric">平均耗时<strong>{float(summary.get('latency_seconds_mean') or 0):.1f}s</strong></div>
</div>
<details><summary>冻结配置、Prompt 与文件指纹</summary><pre>{escaped({'prompt': manifest.get('prompt'), 'inference': manifest.get('inference'), 'generation': manifest.get('generation'), 'artifact_sha256': manifest.get('artifact_sha256')})}</pre></details>
{''.join(cards)}
</main></body></html>"""
    output_path = (args.output or (run_dir / "baseline_visual_report.html")).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    os.chmod(output_path, 0o600)
    print("BASELINE_REPORT_OK")
    print(f"samples={len(predictions)}")
    print(f"report={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
