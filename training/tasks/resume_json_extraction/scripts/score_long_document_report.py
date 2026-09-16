#!/usr/bin/env python3
"""Compare one long-document inference report with its frozen validation gold."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from metrics import sample_counts, summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture-manifest", type=Path, required=True)
    parser.add_argument("--inference-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fixture = json.loads(args.fixture_manifest.read_text(encoding="utf-8"))
    report = json.loads(args.inference_report.read_text(encoding="utf-8"))
    inputs = report.get("model_inputs") or []
    if len(inputs) != 1:
        raise RuntimeError(f"expected one model input, found {len(inputs)}")
    result = inputs[0]
    predicted = result.get("safe_normalized_output")
    gold = fixture["gold"]
    counts = sample_counts(predicted, gold) if isinstance(predicted, dict) else None
    record = {
        "json_parse_ok": result.get("json_parse_ok"),
        "schema_valid": result.get("safe_schema_valid"),
        "raw_output": result.get("raw_output"),
        "truncated": result.get("truncated"),
        "repetitive_output": (result.get("repetition") or {}).get("repetitive"),
        "latency_seconds": result.get("latency_seconds"),
        "error": result.get("error"),
        "counts": counts,
    }
    metrics = summarize([record])
    output = {
        "version": "english_long_pdf_roundtrip_score_v1",
        "sample_id": fixture["sample_id"],
        "pdf_pages": report["summary"]["pdf_pages"],
        "model_inputs": report["summary"]["model_inputs"],
        "input_image_size": result.get("input_image_size"),
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.chmod(args.output, 0o600)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print("LONG_DOCUMENT_SCORE_OK")


if __name__ == "__main__":
    main()

