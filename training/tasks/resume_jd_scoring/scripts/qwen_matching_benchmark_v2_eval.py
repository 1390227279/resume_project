#!/usr/bin/env python3
"""Frozen and resumable Qwen evaluation for Matching Benchmark V2."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import qwen_matching_pilot as pilot


DEFAULT_ROOT = Path("/root/resume/data/matching_benchmark_v2")
DEFAULT_MODEL = Path("/root/resume/models/qwen-7b-chat")
EXPECTED_FIELDS = {"overall_score", "radar_dimensions", "pros", "cons", "advice"}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_release(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = load_json(root / "reports/release_manifest.json")
    if manifest.get("release_status") != "FROZEN" or manifest.get("machine_validation_status") != "VALID":
        raise RuntimeError("benchmark release is not frozen and valid")
    canonical = root / manifest["canonical_source"]
    if sha256(canonical) != manifest["dataset"]["canonical_sha256"]:
        raise RuntimeError("canonical benchmark SHA-256 mismatch")
    inputs = load_jsonl(root / manifest["public_inputs"])
    labels = load_jsonl(root / manifest["private_labels"])
    if len(inputs) != 300 or len(labels) != 300:
        raise RuntimeError(f"expected 300 inputs and labels; got {len(inputs)} and {len(labels)}")
    input_map = {row.get("pair_id"): row for row in inputs}
    label_map = {row.get("pair_id"): row for row in labels}
    if len(input_map) != 300 or len(label_map) != 300 or set(input_map) != set(label_map):
        raise RuntimeError("missing, duplicated, or mismatched pair IDs")
    per_jd: dict[str, list[int]] = defaultdict(list)
    resumes: set[str] = set()
    for pair_id, row in input_map.items():
        if any(key in row for key in ("target", "derived", "audit")):
            raise RuntimeError(f"private label leaked into public input: {pair_id}")
        source = row.get("input") or {}
        if row.get("input_mode") != "structured_json" or not isinstance(source.get("jd_text"), str) or not isinstance(source.get("resume_json"), dict):
            raise RuntimeError(f"invalid public input: {pair_id}")
        label = label_map[pair_id]
        if (row.get("jd_id"), row.get("resume_id")) != (label.get("jd_id"), label.get("resume_id")):
            raise RuntimeError(f"input/label identity mismatch: {pair_id}")
        grade = (label.get("derived") or {}).get("predicted_grade")
        target = ((label.get("target") or {}).get("ai_evaluation") or {})
        if grade not in {1, 2, 3, 4, 5} or not isinstance(target.get("overall_score"), int):
            raise RuntimeError(f"invalid private label: {pair_id}")
        per_jd[str(row["jd_id"])].append(grade)
        resumes.add(str(row["resume_id"]))
    expected = Counter({1: 3, 2: 3, 3: 3, 4: 3, 5: 3})
    if len(per_jd) != 20 or any(Counter(values) != expected for values in per_jd.values()):
        raise RuntimeError("expected 20 JDs with three candidates in each grade")
    if len(resumes) != 300:
        raise RuntimeError("expected 300 unique resumes")
    return inputs, labels, manifest


def load_external_resumes(path: Path | None) -> dict[str, dict[str, Any]] | None:
    if path is None:
        return None
    rows = load_jsonl(path.resolve())
    values: dict[str, dict[str, Any]] = {}
    for line_number, row in enumerate(rows, 1):
        resume_id = str(row.get("resume_id") or "").strip()
        if not resume_id or resume_id in values:
            raise RuntimeError(f"external resume row {line_number} has missing/duplicate resume_id")
        parsed = row.get("parsed_output")
        raw_text = str(row.get("raw_text") or row.get("fallback_raw_text") or "").strip()
        selected = str(row.get("selected_source") or "")
        if isinstance(parsed, dict):
            values[resume_id] = {"mode": "structured_json", "value": parsed, "selected_source": selected}
        elif raw_text:
            values[resume_id] = {"mode": "raw_text", "value": raw_text, "selected_source": selected}
        else:
            # Preserve complete benchmark coverage without leaking GT. Qwen sees an explicit empty OCR result.
            values[resume_id] = {"mode": "raw_text", "value": "", "selected_source": selected or "failed"}
    return values


def prompt_messages(
    row: dict[str, Any], external_resumes: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, str]]:
    source = row["input"]
    if external_resumes is None:
        resume_mode = "structured_json"
        resume_value: Any = source["resume_json"]
    else:
        external = external_resumes.get(str(row["resume_id"]))
        if external is None:
            raise RuntimeError(f"external resume input missing: {row['resume_id']}")
        resume_mode = str(external["mode"])
        resume_value = external["value"]
        selected_source = str(external.get("selected_source") or "")
    if resume_mode == "structured_json":
        resume_block = "Structured resume JSON:\n" + json.dumps(
            resume_value, ensure_ascii=False, separators=(",", ":")
        )
    else:
        if selected_source == "benchmark_gt_raw_text":
            resume_block = "Resume raw text:\n" + str(resume_value)
        else:
            resume_block = (
                "OCR resume text (may contain recognition noise; score only visible evidence):\n"
                + str(resume_value)
            )
    return [
        {"role": "system", "content": pilot.SYSTEM_PROMPT},
        {"role": "user", "content": "Job description:\n" + source["jd_text"] + "\n\n" + resume_block},
    ]


def validate_command(args: argparse.Namespace) -> None:
    inputs, labels, manifest = validate_release(args.benchmark.resolve())
    tokenizer = pilot.load_tokenizer(args.model.resolve())
    lengths = [len(tokenizer.apply_chat_template(prompt_messages(row), tokenize=True, add_generation_prompt=True)) for row in inputs]
    if max(lengths) > args.max_prompt_tokens:
        raise RuntimeError(f"maximum prompt length {max(lengths)} exceeds {args.max_prompt_tokens}")
    print(json.dumps({
        "benchmark_id": manifest["benchmark_id"], "pairs": len(inputs), "labels": len(labels),
        "jd_count": 20, "unique_resume_count": 300,
        "prompt_tokens": {"min": min(lengths), "mean": sum(lengths) / len(lengths), "max": max(lengths)},
        "public_inputs_sha256": sha256(args.benchmark / manifest["public_inputs"]),
        "private_labels_sha256": sha256(args.benchmark / manifest["private_labels"]),
        "labels_sent_to_model": False,
    }, ensure_ascii=False, indent=2))
    print("BENCHMARK_V2_VALIDATE_OK", flush=True)


def infer_command(args: argparse.Namespace) -> None:
    inputs, _, manifest = validate_release(args.benchmark.resolve())
    external_resumes = load_external_resumes(args.external_resumes)
    if external_resumes is not None:
        expected_resumes = {str(row["resume_id"]) for row in inputs}
        if set(external_resumes) != expected_resumes:
            missing = sorted(expected_resumes - set(external_resumes))
            foreign = sorted(set(external_resumes) - expected_resumes)
            raise RuntimeError(f"external resume coverage mismatch missing={missing[:5]} foreign={foreign[:5]}")
    expected_ids = {row["pair_id"] for row in inputs}
    existing = load_jsonl(args.output) if args.output.exists() else []
    existing_ids = {row.get("pair_id") for row in existing}
    if len(existing_ids) != len(existing) or not existing_ids.issubset(expected_ids):
        raise RuntimeError("prediction output contains duplicate or foreign pair IDs")
    remaining = [row for row in inputs if row["pair_id"] not in existing_ids]
    print(f"INFER_START done={len(existing)} remaining={len(remaining)} adapter={args.adapter}", flush=True)
    if not remaining:
        print("BENCHMARK_V2_INFER_ALREADY_COMPLETE", flush=True)
        return
    pilot.selected_gpu_idle(args.device)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    tokenizer = pilot.load_tokenizer(args.model.resolve())
    adapter = args.adapter.resolve() if args.adapter else None
    model = pilot.model_load(args.model.resolve(), adapter, torch)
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
                prompt_messages(row, external_resumes), tokenize=True, add_generation_prompt=True
            ))
            if len(ids) > args.max_prompt_tokens:
                raise RuntimeError(f"prompt too long: {row['pair_id']} tokens={len(ids)}")
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            started = time.time()
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                generated = model.generate(
                    input_ids=input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=args.max_new_tokens,
                    do_sample=False, num_beams=1,
                )
            raw = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            parsed = pilot.extract_json(raw)
            score = parsed.get("overall_score") if isinstance(parsed, dict) else None
            score_valid = type(score) is int and 0 <= score <= 100
            result = {
                "benchmark_id": manifest["benchmark_id"], "pair_id": row["pair_id"], "jd_id": row["jd_id"],
                "resume_id": row["resume_id"], "raw_output": raw, "prediction": parsed,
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
                "generated_tokens": int(generated.shape[1] - input_ids.shape[1]),
                "latency_seconds": time.time() - started,
            }
            stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            completed = len(existing) + offset
            print(f"INFER {completed}/300 pair={row['pair_id']} score={result['model_score']} "
                  f"json={result['json_parseable']} schema={result['schema_valid']} "
                  f"seconds={result['latency_seconds']:.1f}", flush=True)
    print("BENCHMARK_V2_INFER_OK", flush=True)


def mean_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index], reverse=True)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def spearman(gold: list[int], scores: list[float]) -> float:
    x, y = mean_ranks([float(value) for value in gold]), mean_ranks(scores)
    x_mean, y_mean = sum(x) / len(x), sum(y) / len(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))
    denominator = math.sqrt(sum((a - x_mean) ** 2 for a in x) * sum((b - y_mean) ** 2 for b in y))
    return numerator / denominator if denominator else 0.0


def ndcg(gold: list[int], scores: list[float], k: int) -> float:
    k = min(k, len(gold))
    ideal = sum((2 ** grade - 1) / math.log2(position + 2) for position, grade in enumerate(sorted(gold, reverse=True)[:k]))
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    total = 0.0
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        discount = sum(1 / math.log2(position + 2) for position in range(start, min(end, k)))
        total += sum(2 ** gold[order[position]] - 1 for position in range(start, end)) * discount / (end - start)
        start = end
    return total / ideal if ideal else 0.0


def pairwise_accuracy(gold: list[int], scores: list[float]) -> float:
    correct = total = 0
    for left in range(len(gold)):
        for right in range(left + 1, len(gold)):
            if gold[left] == gold[right]:
                continue
            total += 1
            if (gold[left] > gold[right]) == (scores[left] > scores[right]) and scores[left] != scores[right]:
                correct += 1
    return correct / total if total else 0.0


def ranking_metrics(gold: list[int], scores: list[float]) -> dict[str, float]:
    return {"ndcg_at_5": ndcg(gold, scores, 5), "spearman": spearman(gold, scores),
            "pairwise_accuracy": pairwise_accuracy(gold, scores)}


def score_to_grade(score: int) -> int:
    return max(1, min(5, math.ceil(score / 20)))


def score_command(args: argparse.Namespace) -> None:
    _, labels, manifest = validate_release(args.benchmark.resolve())
    label_map = {row["pair_id"]: row for row in labels}
    models: dict[str, Any] = {}
    for specification in args.prediction:
        name, path_text = specification.split("=", 1)
        path = Path(path_text).resolve()
        predictions = load_jsonl(path)
        pred_map = {row.get("pair_id"): row for row in predictions}
        if len(predictions) != 300 or len(pred_map) != 300 or set(pred_map) != set(label_map):
            raise RuntimeError(f"{name}: predictions must contain all 300 unique benchmark pairs")
        groups: dict[str, list[tuple[int, int, dict[str, Any]]]] = defaultdict(list)
        for pair_id, label in label_map.items():
            prediction = pred_map[pair_id]
            if (label["jd_id"], label["resume_id"]) != (prediction["jd_id"], prediction["resume_id"]):
                raise RuntimeError(f"{name}: prediction identity mismatch: {pair_id}")
            grade = int(label["derived"]["predicted_grade"])
            target_score = int(label["target"]["ai_evaluation"]["overall_score"])
            groups[label["jd_id"]].append((grade, target_score, prediction))
        per_jd: dict[str, Any] = {}
        absolute_errors: list[float] = []
        grade_errors: list[float] = []
        for jd_id, records in sorted(groups.items()):
            gold = [row[0] for row in records]
            scores = [float(row[2]["model_score"]) if row[2].get("model_score") is not None else -1.0 for row in records]
            strict_scores = [float(row[2]["model_score"]) if row[2].get("schema_valid") and row[2].get("model_score") is not None else -1.0 for row in records]
            per_jd[jd_id] = {"score_ranking": ranking_metrics(gold, scores),
                             "strict_schema_ranking": ranking_metrics(gold, strict_scores)}
            for grade, target_score, prediction in records:
                if prediction.get("model_score") is not None:
                    absolute_errors.append(abs(float(prediction["model_score"]) - target_score))
                    grade_errors.append(abs(score_to_grade(int(prediction["model_score"])) - grade))
        macro = {variant: {metric: sum(per_jd[jd][variant][metric] for jd in per_jd) / len(per_jd)
                           for metric in ("ndcg_at_5", "spearman", "pairwise_accuracy")}
                 for variant in ("score_ranking", "strict_schema_ranking")}
        models[name] = {
            "prediction_path": str(path), "prediction_sha256": sha256(path),
            "json_parse_rate": sum(bool(row.get("json_parseable")) for row in predictions) / 300,
            "schema_valid_rate": sum(bool(row.get("schema_valid")) for row in predictions) / 300,
            "score_available_rate": sum(row.get("model_score") is not None for row in predictions) / 300,
            "overall_score_mae_available_only": sum(absolute_errors) / len(absolute_errors) if absolute_errors else None,
            "grade_mae_available_only": sum(grade_errors) / len(grade_errors) if grade_errors else None,
            "macro": macro, "per_jd": per_jd,
        }
    report = {
        "benchmark_id": manifest["benchmark_id"], "benchmark_release": manifest["frozen_on"],
        "sample_count": 300, "jd_count": 20, "unique_resume_count": 300,
        "primary_metrics": ["macro.score_ranking.ndcg_at_5", "macro.score_ranking.spearman", "macro.score_ranking.pairwise_accuracy"],
        "grade_definition": "label derived.predicted_grade; predicted score mapped as 0-20=>1, 21-40=>2, 41-60=>3, 61-80=>4, 81-100=>5",
        "invalid_prediction_policy": "missing score is ranked below every valid score; strict variant also ranks schema-invalid output last",
        "labels_sent_to_model": False, "models": models,
    }
    atomic_json(args.output, report)
    print(json.dumps({name: {"json_parse_rate": value["json_parse_rate"], "schema_valid_rate": value["schema_valid_rate"],
                                  "score_available_rate": value["score_available_rate"], "macro": value["macro"]}
                      for name, value in models.items()}, ensure_ascii=False, indent=2))
    print(f"BENCHMARK_V2_SCORE_OK output={args.output}", flush=True)


def self_test(_: argparse.Namespace) -> None:
    gold = [5, 4, 3, 2, 1]
    assert abs(ndcg(gold, [5, 4, 3, 2, 1], 5) - 1.0) < 1e-12
    assert abs(spearman(gold, [5, 4, 3, 2, 1]) - 1.0) < 1e-12
    assert pairwise_accuracy(gold, [5, 4, 3, 2, 1]) == 1.0
    assert pairwise_accuracy(gold, [1, 2, 3, 4, 5]) == 0.0
    assert score_to_grade(0) == 1 and score_to_grade(20) == 1 and score_to_grade(21) == 2 and score_to_grade(100) == 5
    print("BENCHMARK_V2_SELF_TEST_OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--benchmark", type=Path, default=DEFAULT_ROOT)
    validate.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    validate.add_argument("--max-prompt-tokens", type=int, default=8192)
    validate.set_defaults(func=validate_command)
    infer = sub.add_parser("infer")
    infer.add_argument("--benchmark", type=Path, default=DEFAULT_ROOT)
    infer.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    infer.add_argument("--adapter", type=Path)
    infer.add_argument(
        "--external-resumes", type=Path,
        help="Complete-chain JSONL keyed by resume_id. Uses parsed_output or fallback_raw_text; never GT resume fields.",
    )
    infer.add_argument("--device", type=int, default=1)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--max-prompt-tokens", type=int, default=8192)
    infer.add_argument("--max-new-tokens", type=int, default=512)
    infer.set_defaults(func=infer_command)
    score = sub.add_parser("score")
    score.add_argument("--benchmark", type=Path, default=DEFAULT_ROOT)
    score.add_argument("--prediction", action="append", required=True, help="name=path; repeat for comparisons")
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(func=score_command)
    sub.add_parser("self-test").set_defaults(func=self_test)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
