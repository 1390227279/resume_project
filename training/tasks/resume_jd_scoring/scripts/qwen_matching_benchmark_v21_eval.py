#!/usr/bin/env python3
"""Evaluate Base and LoRA Qwen on Benchmark V2.1 New200 or Expanded500.

Expanded500 is a read-only union of the frozen Core300 benchmark and the
V2.1 New200 extension.  Inference is resumable, so callers may seed an output
file with the already-finished Core300 predictions and only run the new rows.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import qwen_matching_benchmark_v2_eval as core_eval
import qwen_matching_pilot as pilot


DEFAULT_ROOT = Path("/root/resume/data/matching_benchmark_v2_1")
DEFAULT_MODEL = Path("/root/resume/models/qwen-7b-chat")
SCOPES = ("new200", "expanded500")


def load_new(root: Path) -> tuple[list[dict], list[dict]]:
    inputs = core_eval.load_jsonl(root / "public_inputs/new_boundary_pairs.jsonl")
    labels = core_eval.load_jsonl(root / "labels_private/new_boundary_labels.jsonl")
    if len(inputs) != 200 or len(labels) != 200:
        raise RuntimeError(f"expected 200 inputs and labels; got {len(inputs)} and {len(labels)}")
    input_map = {row.get("pair_id"): row for row in inputs}
    label_map = {row.get("pair_id"): row for row in labels}
    if len(input_map) != 200 or len(label_map) != 200 or set(input_map) != set(label_map):
        raise RuntimeError("missing, duplicated, or mismatched pair IDs")
    per_jd = Counter()
    resumes = set()
    for pair_id, row in input_map.items():
        if any(key in row for key in ("target", "derived", "audit", "boundary_type", "design_brief")):
            raise RuntimeError(f"private data leaked into public input: {pair_id}")
        source = row.get("input") or {}
        if row.get("input_mode") != "structured_json" or not isinstance(source.get("jd_text"), str) or not isinstance(source.get("resume_json"), dict):
            raise RuntimeError(f"invalid public input: {pair_id}")
        label = label_map[pair_id]
        if (row.get("jd_id"), row.get("resume_id")) != (label.get("jd_id"), label.get("resume_id")):
            raise RuntimeError(f"input/label identity mismatch: {pair_id}")
        grade = (label.get("derived") or {}).get("predicted_grade")
        score = ((label.get("target") or {}).get("ai_evaluation") or {}).get("overall_score")
        if grade not in {1, 2, 3, 4, 5} or type(score) is not int or not 0 <= score <= 100:
            raise RuntimeError(f"invalid private label: {pair_id}")
        per_jd[str(row["jd_id"])] += 1
        resumes.add(str(row["resume_id"]))
    if len(per_jd) != 20 or set(per_jd.values()) != {10} or len(resumes) != 200:
        raise RuntimeError("expected 20 JDs, 10 pairs per JD, and 200 unique resumes")
    return inputs, labels


def load_scope(root: Path, scope: str) -> tuple[list[dict], list[dict], str]:
    new_inputs, new_labels = load_new(root)
    if scope == "new200":
        return new_inputs, new_labels, "matching_benchmark_v2_1_new_boundary_200"
    if scope != "expanded500":
        raise RuntimeError(f"unsupported scope: {scope}")
    core_root = root.parent / "matching_benchmark_v2"
    core_inputs, core_labels, _ = core_eval.validate_release(core_root)
    inputs = core_inputs + new_inputs
    labels = core_labels + new_labels
    pair_ids = [str(row["pair_id"]) for row in inputs]
    resume_ids = [str(row["resume_id"]) for row in inputs]
    counts = Counter(str(row["jd_id"]) for row in inputs)
    if len(inputs) != 500 or len(labels) != 500:
        raise RuntimeError("Expanded500 must contain 500 inputs and labels")
    if len(set(pair_ids)) != 500 or len(set(resume_ids)) != 500:
        raise RuntimeError("Expanded500 pair IDs and resume IDs must be unique")
    if len(counts) != 20 or set(counts.values()) != {25}:
        raise RuntimeError("Expanded500 must contain 25 candidates for each of 20 JDs")
    return inputs, labels, "matching_benchmark_v2_1_expanded_500"


def external_resumes_for_scope(path: Path | None, inputs: list[dict]) -> dict[str, dict[str, Any]] | None:
    values = core_eval.load_external_resumes(path)
    if values is None:
        return None
    expected = {str(row["resume_id"]) for row in inputs}
    if set(values) != expected:
        missing = sorted(expected - set(values))
        foreign = sorted(set(values) - expected)
        raise RuntimeError(f"external resume coverage mismatch missing={missing[:5]} foreign={foreign[:5]}")
    return values


def validate_command(args: argparse.Namespace) -> None:
    inputs, labels, benchmark_id = load_scope(args.benchmark.resolve(), args.scope)
    tokenizer = pilot.load_tokenizer(args.model.resolve())
    lengths = [len(tokenizer.apply_chat_template(core_eval.prompt_messages(row), tokenize=True, add_generation_prompt=True)) for row in inputs]
    if max(lengths) > args.max_prompt_tokens:
        raise RuntimeError(f"maximum prompt length {max(lengths)} exceeds {args.max_prompt_tokens}")
    print(json.dumps({
        "benchmark_id": benchmark_id, "scope": args.scope, "pairs": len(inputs), "labels": len(labels),
        "jd_count": 20, "unique_resume_count": len({row["resume_id"] for row in inputs}),
        "prompt_tokens": {"min": min(lengths), "mean": sum(lengths) / len(lengths), "max": max(lengths)},
        "public_inputs_sha256": core_eval.sha256(args.benchmark / "public_inputs/new_boundary_pairs.jsonl"),
        "private_labels_sha256": core_eval.sha256(args.benchmark / "labels_private/new_boundary_labels.jsonl"),
        "labels_sent_to_model": False,
    }, ensure_ascii=False, indent=2))
    print("BENCHMARK_V21_VALIDATE_OK", flush=True)


def infer_command(args: argparse.Namespace) -> None:
    inputs, _, benchmark_id = load_scope(args.benchmark.resolve(), args.scope)
    external_resumes = external_resumes_for_scope(args.external_resumes, inputs)
    expected_ids = {row["pair_id"] for row in inputs}
    existing = core_eval.load_jsonl(args.output) if args.output.exists() else []
    existing_ids = {row.get("pair_id") for row in existing}
    if len(existing_ids) != len(existing) or not existing_ids.issubset(expected_ids):
        raise RuntimeError("prediction output contains duplicate or foreign pair IDs")
    remaining = [row for row in inputs if row["pair_id"] not in existing_ids]
    print(f"INFER_START done={len(existing)} remaining={len(remaining)} adapter={args.adapter}", flush=True)
    if not remaining:
        print("BENCHMARK_V21_INFER_ALREADY_COMPLETE", flush=True)
        return
    pilot.selected_gpu_idle(args.device)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    tokenizer = pilot.load_tokenizer(args.model.resolve())
    model = pilot.model_load(args.model.resolve(), args.adapter.resolve() if args.adapter else None, torch)
    device = torch.device("cuda:0")
    model.to(device)
    model.generation_config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as stream:
        for offset, row in enumerate(remaining, 1):
            ids = list(tokenizer.apply_chat_template(
                core_eval.prompt_messages(row, external_resumes), tokenize=True, add_generation_prompt=True
            ))
            if len(ids) > args.max_prompt_tokens:
                raise RuntimeError(f"prompt too long: {row['pair_id']} tokens={len(ids)}")
            import torch
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            started = time.time()
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                generated = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                           max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
            raw = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            parsed = pilot.extract_json(raw)
            score = parsed.get("overall_score") if isinstance(parsed, dict) else None
            score_valid = type(score) is int and 0 <= score <= 100
            result = {
                "benchmark_id": benchmark_id, "pair_id": row["pair_id"],
                "jd_id": row["jd_id"], "resume_id": row["resume_id"], "raw_output": raw, "prediction": parsed,
                "json_parseable": parsed is not None, "schema_valid": pilot.validate_prediction(parsed),
                "model_score": score if score_valid else None, "prompt_tokens": len(ids),
                "resume_input_mode": (
                    external_resumes[str(row["resume_id"])]["mode"] if external_resumes is not None
                    else "gt_structured_json"
                ),
                "resume_input_source": (
                    external_resumes[str(row["resume_id"])]["selected_source"] if external_resumes is not None
                    else "benchmark_gt"
                ),
                "generated_tokens": int(generated.shape[1] - input_ids.shape[1]), "latency_seconds": time.time() - started,
            }
            stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            print(f"INFER {len(existing)+offset}/{len(inputs)} pair={row['pair_id']} score={result['model_score']} "
                  f"json={result['json_parseable']} schema={result['schema_valid']} seconds={result['latency_seconds']:.1f}", flush=True)
    print("BENCHMARK_V21_INFER_OK", flush=True)


def model_metrics(labels: list[dict], predictions: list[dict]) -> dict:
    label_map = {row["pair_id"]: row for row in labels}
    pred_map = {row.get("pair_id"): row for row in predictions}
    if len(predictions) != len(labels) or len(pred_map) != len(labels) or set(pred_map) != set(label_map):
        raise RuntimeError("predictions do not exactly match labels")
    groups = defaultdict(list)
    absolute_errors, grade_errors = [], []
    for pair_id, label in label_map.items():
        prediction = pred_map[pair_id]
        grade = int(label["derived"]["predicted_grade"])
        target_score = int(label["target"]["ai_evaluation"]["overall_score"])
        groups[label["jd_id"]].append((grade, target_score, prediction))
        if prediction.get("model_score") is not None:
            absolute_errors.append(abs(float(prediction["model_score"]) - target_score))
            grade_errors.append(abs(core_eval.score_to_grade(int(prediction["model_score"])) - grade))
    per_jd = {}
    for jd_id, records in sorted(groups.items()):
        gold = [row[0] for row in records]
        target_scores = [row[1] for row in records]
        scores = [float(row[2]["model_score"]) if row[2].get("model_score") is not None else -1.0 for row in records]
        strict = [float(row[2]["model_score"]) if row[2].get("schema_valid") and row[2].get("model_score") is not None else -1.0 for row in records]
        per_jd[jd_id] = {"score_ranking": core_eval.ranking_metrics(gold, scores),
                         "strict_schema_ranking": core_eval.ranking_metrics(gold, strict),
                         "target_score_ranking": {
                             "spearman": core_eval.spearman(target_scores, scores),
                             "pairwise_accuracy": core_eval.pairwise_accuracy(target_scores, scores),
                         }}
    macro = {variant: {metric: sum(per_jd[jd][variant][metric] for jd in per_jd) / len(per_jd)
                       for metric in ("ndcg_at_5", "spearman", "pairwise_accuracy")}
             for variant in ("score_ranking", "strict_schema_ranking")}
    macro["target_score_ranking"] = {
        metric: sum(per_jd[jd]["target_score_ranking"][metric] for jd in per_jd) / len(per_jd)
        for metric in ("spearman", "pairwise_accuracy")
    }
    count = len(predictions)
    return {
        "json_parse_rate": sum(bool(row.get("json_parseable")) for row in predictions) / count,
        "schema_valid_rate": sum(bool(row.get("schema_valid")) for row in predictions) / count,
        "score_available_rate": sum(row.get("model_score") is not None for row in predictions) / count,
        "overall_score_mae_available_only": sum(absolute_errors) / len(absolute_errors) if absolute_errors else None,
        "grade_mae_available_only": sum(grade_errors) / len(grade_errors) if grade_errors else None,
        "macro": macro, "per_jd": per_jd,
    }


def score_command(args: argparse.Namespace) -> None:
    _, labels, benchmark_id = load_scope(args.benchmark.resolve(), args.scope)
    models = {}
    for specification in args.prediction:
        name, path_text = specification.split("=", 1)
        path = Path(path_text).resolve()
        models[name] = {"prediction_path": str(path), "prediction_sha256": core_eval.sha256(path),
                        **model_metrics(labels, core_eval.load_jsonl(path))}
    report = {"benchmark_id": benchmark_id, "scope": args.scope, "sample_count": len(labels),
              "jd_count": 20, "labels_sent_to_model": False, "models": models}
    core_eval.atomic_json(args.output, report)
    print(json.dumps({name: value["macro"] for name, value in models.items()}, ensure_ascii=False, indent=2))
    print(f"BENCHMARK_V21_SCORE_OK output={args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--benchmark", type=Path, default=DEFAULT_ROOT)
    validate.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    validate.add_argument("--max-prompt-tokens", type=int, default=8192)
    validate.add_argument("--scope", choices=SCOPES, default="new200")
    validate.set_defaults(func=validate_command)
    infer = sub.add_parser("infer")
    infer.add_argument("--benchmark", type=Path, default=DEFAULT_ROOT)
    infer.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    infer.add_argument("--adapter", type=Path)
    infer.add_argument("--device", type=int, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--max-prompt-tokens", type=int, default=8192)
    infer.add_argument("--max-new-tokens", type=int, default=512)
    infer.add_argument("--scope", choices=SCOPES, default="new200")
    infer.add_argument("--external-resumes", type=Path)
    infer.set_defaults(func=infer_command)
    score = sub.add_parser("score")
    score.add_argument("--benchmark", type=Path, default=DEFAULT_ROOT)
    score.add_argument("--prediction", action="append", required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--scope", choices=SCOPES, default="new200")
    score.set_defaults(func=score_command)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
