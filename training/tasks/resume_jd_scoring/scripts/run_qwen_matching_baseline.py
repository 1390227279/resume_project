#!/usr/bin/env python3
"""Run the controlled Qwen matching ablation on the English benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
import math
import re
import time
from pathlib import Path
from typing import Any

RADAR_DIMENSIONS = ("technical", "experience", "education", "communication", "leadership", "stability")


def complete_resume_content(record: dict[str, Any]) -> tuple[str, str]:
    parsed = record.get("parsed_output")
    if record.get("schema_valid") and isinstance(parsed, dict):
        return json.dumps(parsed, ensure_ascii=False, separators=(",", ":")), "json"
    text = record.get("fallback_raw_text")
    if isinstance(text, str) and text.strip():
        return text, "ocr_raw_text"
    raise RuntimeError("V3_JSON_AND_OCR_TEXT_UNAVAILABLE")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def first_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    if start < 0:
        return None
    decoder = json.JSONDecoder()
    try:
        value, _ = decoder.raw_decode(text[start:])
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text[start:], flags=re.DOTALL)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def score_from_response(value: dict[str, Any] | None) -> float | None:
    if not value:
        return None
    evaluation = value.get("ai_evaluation", value)
    if not isinstance(evaluation, dict):
        return None
    score = evaluation.get("overall_score")
    try:
        score = float(score)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) and 0 <= score <= 100 else None


def load_resume_content(root: Path, row: dict[str, str], condition: str) -> str:
    resume_id = row["resume_id"]
    if condition == "gt_raw_text":
        return (root / row["raw_text_file"]).read_text(encoding="utf-8")
    if condition == "gt_json":
        value = json.loads((root / row["gt_json_file"]).read_text(encoding="utf-8"))
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    raise RuntimeError(f"unsupported condition: {condition} for {resume_id}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--condition", choices=("gt_raw_text", "gt_json", "v3_json", "v3_complete"), required=True
    )
    parser.add_argument(
        "--external-jsonl",
        type=Path,
        help="JSONL keyed by resume_id; used when --condition=v3_json",
    )
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-predictions", type=Path, required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=6144)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--pair-ids-file", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.condition in ("v3_json", "v3_complete") and not args.external_jsonl:
        raise RuntimeError("--external-jsonl is required for V3 conditions")

    if args.output_jsonl.exists() or args.output_predictions.exists():
        raise RuntimeError("output file already exists")
    root = args.benchmark_root.resolve()
    jd_rows = read_csv(root / "manifests/jd_manifest.csv")
    resume_rows = read_csv(root / "manifests/resume_manifest.csv")
    pair_rows = read_csv(root / "manifests/pair_manifest.csv")
    jd_text = {
        row["jd_id"]: (root / row["source_file"]).read_text(encoding="utf-8")
        for row in jd_rows
    }
    resume_by_id = {row["resume_id"]: row for row in resume_rows}
    external_json_by_id: dict[str, dict[str, Any]] = {}
    external_records: dict[str, dict[str, Any]] = {}
    if args.external_jsonl:
        for line in args.external_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item["resume_id"] in external_records:
                raise RuntimeError("Duplicate external resume ID")
            external_records[item["resume_id"]] = item
            parsed = item.get("parsed_output")
            if isinstance(parsed, dict):
                external_json_by_id[item["resume_id"]] = parsed
    pairs = pair_rows[: args.limit] if args.limit > 0 else pair_rows
    if args.pair_ids_file:
        wanted = {
            line.strip()
            for line in args.pair_ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        pairs = [pair for pair in pairs if pair["pair_id"] in wanted]
        if not pairs:
            raise RuntimeError("pair ID filter selected no pairs")
    for pair in pairs:
        if pair["resume_id"] not in resume_by_id:
            raise RuntimeError(f"resume is missing: {pair['resume_id']}")
        if args.condition == "v3_complete" and pair["resume_id"] not in external_records:
            raise RuntimeError(f"Extraction record missing: {pair['resume_id']}")

    if args.validate_only:
        sources = {}
        for pair in pairs:
            if args.condition == "v3_complete":
                try:
                    _text, source = complete_resume_content(external_records[pair["resume_id"]])
                except RuntimeError:
                    source = "unavailable"
                sources[source] = sources.get(source, 0) + 1
        print(json.dumps({"pair_count": len(pairs), "input_source_counts": sources}, indent=2))
        print("QWEN_MATCHING_INPUTS_OK")
        return 0

    if args.condition == "v3_complete":
        from run_v3_complete_extraction import ensure_gpu_idle
        ensure_gpu_idle(args.device)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_predictions.parent.mkdir(parents=True, exist_ok=True)

    system_prompt = (
        "You are a rigorous HR evaluator. The input is an English job description and "
        "a candidate resume. Return exactly one JSON object with ai_evaluation containing "
        "overall_score as an integer from 0 to 100, radar_dimensions, pros, cons, and advice. "
        "Do not return Markdown or explanations."
    )
    if args.condition in ("gt_json", "v3_json", "v3_complete"):
        system_prompt = (
            "You are a rigorous HR evaluator. The input is an English job description and "
            "a schema-valid structured resume JSON. Do not rewrite resume facts. Return exactly "
            "one JSON object with ai_evaluation containing overall_score as an integer from 0 "
            "to 100, radar_dimensions, pros, cons, and advice. Do not return Markdown."
        )

    print(f"loading_model={args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map="cuda:0",
        trust_remote_code=True,
        local_files_only=True,
    ).eval()
    torch.cuda.reset_peak_memory_stats()
    completed = 0
    valid_scores = 0
    input_source_counts = {}
    started_all = time.perf_counter()
    with args.output_jsonl.open("w", encoding="utf-8") as jsonl, args.output_predictions.open(
        "w", encoding="utf-8", newline=""
    ) as predictions:
        writer = csv.DictWriter(
            predictions, fieldnames=("pair_id", "jd_id", "resume_id", "model_score")
        )
        writer.writeheader()
        for index, pair in enumerate(pairs, start=1):
            started = time.perf_counter()
            response = ""
            parsed = None
            error = None
            input_source = args.condition
            try:
                if args.condition == "v3_complete":
                    resume_content, input_source = complete_resume_content(external_records[pair["resume_id"]])
                elif args.condition == "v3_json":
                    if pair["resume_id"] not in external_json_by_id:
                        raise RuntimeError(
                            f"EXTRACTION_MISSING:{pair['resume_id']}"
                        )
                    resume_content = json.dumps(
                        external_json_by_id[pair["resume_id"]],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                else:
                    resume_content = load_resume_content(
                        root, resume_by_id[pair["resume_id"]], args.condition
                    )
                user_prompt = (
                    f"JOB DESCRIPTION:\n{jd_text[pair['jd_id']]}\n\n"
                    f"CANDIDATE RESUME ({args.condition}):\n{resume_content}\n\n"
                    "Return only the required JSON object."
                )
                effective_system_prompt = system_prompt
                if args.condition == "v3_complete":
                    if input_source == "ocr_raw_text":
                        effective_system_prompt = (
                            "You are a rigorous HR evaluator. The input is an English JD and "
                            "OCR resume text which may contain noise. Use only visible facts; "
                            "do not guess missing facts. Return one JSON object with ai_evaluation "
                            "containing overall_score (integer 0 to 100), radar_dimensions, "
                            "pros, cons, and advice. Do not return Markdown."
                        )
                    effective_system_prompt += (
                        " radar_dimensions must contain exactly technical, experience, education, "
                        "communication, leadership, and stability, each an integer from 0 to 100."
                    )
                messages = [
                    {"role": "system", "content": effective_system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer([prompt], return_tensors="pt")
                if inputs.input_ids.shape[-1] > args.max_input_tokens:
                    head = args.max_input_tokens * 3 // 4
                    tail = args.max_input_tokens - head
                    inputs["input_ids"] = torch.cat(
                        (inputs.input_ids[:, :head], inputs.input_ids[:, -tail:]), dim=1
                    )
                    inputs["attention_mask"] = torch.cat(
                        (inputs.attention_mask[:, :head], inputs.attention_mask[:, -tail:]),
                        dim=1,
                    )
                inputs = inputs.to("cuda:0")
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                new_tokens = generated[:, inputs.input_ids.shape[-1] :]
                response = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]
                parsed = first_json_object(response)
                score = score_from_response(parsed)
                if args.condition == "v3_complete" and score is not None:
                    radar = (parsed.get("ai_evaluation", parsed) or {}).get("radar_dimensions")
                    if not isinstance(radar, dict) or any(
                        isinstance(radar.get(key), bool)
                        or not isinstance(radar.get(key), int)
                        or not math.isfinite(radar[key]) or not 0 <= radar[key] <= 100
                        for key in RADAR_DIMENSIONS
                    ):
                        score = None
                        error = "SIX_RADAR_DIMENSIONS_INVALID"
                if score is not None:
                    valid_scores += 1
                    writer.writerow(
                        {
                            "pair_id": pair["pair_id"],
                            "jd_id": pair["jd_id"],
                            "resume_id": pair["resume_id"],
                            "model_score": score,
                        }
                    )
                else:
                    error = error or "OVERALL_SCORE_MISSING"
                completed += 1
            except Exception as exc:  # retain one-pair failure and continue
                error = f"{type(exc).__name__}: {exc}"
                score = None
            row = {
                "pair_id": pair["pair_id"],
                "jd_id": pair["jd_id"],
                "resume_id": pair["resume_id"],
                "condition": args.condition,
                "input_source": input_source,
                "overall_score": score,
                "raw_response": response,
                "parsed_response": parsed,
                "error": error,
                "latency_seconds": round(time.perf_counter() - started, 6),
            }
            jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")
            input_source_counts[input_source] = input_source_counts.get(input_source, 0) + 1
            jsonl.flush()
            predictions.flush()
            print(
                f"sample={index}/{len(pairs)} pair={pair['pair_id']} "
                f"score={score if score is not None else 'NA'} "
                f"seconds={row['latency_seconds']:.2f} error={error or 'none'}",
                flush=True,
            )
            torch.cuda.empty_cache()

    meta = {
        "version": 1,
        "condition": args.condition,
        "model_path": str(args.model_path.resolve()),
        "sample_count": len(pairs),
        "completed": completed,
        "valid_scores": valid_scores,
        "input_source_counts": input_source_counts,
        "elapsed_seconds": round(time.perf_counter() - started_all, 3),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2),
    }
    meta_path = args.output_jsonl.with_suffix(args.output_jsonl.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"output_jsonl={args.output_jsonl}")
    print(f"output_predictions={args.output_predictions}")
    print("QWEN_MATCHING_BASELINE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
