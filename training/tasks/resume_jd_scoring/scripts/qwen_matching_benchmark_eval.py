#!/usr/bin/env python3
"""Frozen, resumable GT-JSON matching benchmark for Qwen pilot adapters.

Build inputs locally without labels, infer on the GPU server, and score locally
against labels. Benchmark identifiers are never included in model prompts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_BENCHMARK = Path(r"D:\resume-parser\data\matching_benchmark")
DEFAULT_OUTPUT = DEFAULT_BENCHMARK / "results" / "qwen_v2_20260927"
DEFAULT_MODEL = Path("/root/resume/models/qwen-7b-chat")
MODEL_FIELDS = {"overall_score", "radar_dimensions", "pros", "cons", "advice"}


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def jsonl_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or out-of-root benchmark file: {name}")
    return path


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_labels(labels: list[dict[str, str]], pairs: list[dict[str, str]]) -> None:
    if len(labels) != 150 or len(pairs) != 150:
        raise ValueError(f"Expected 150 labels and pairs, got {len(labels)} and {len(pairs)}")
    label_map = {row["pair_id"]: row for row in labels}
    pair_map = {row["pair_id"]: row for row in pairs}
    if len(label_map) != 150 or len(pair_map) != 150 or set(label_map) != set(pair_map):
        raise ValueError("Missing or duplicate label/pair IDs")
    per_jd: dict[str, list[int]] = defaultdict(list)
    for pair_id, pair in pair_map.items():
        label = label_map[pair_id]
        if (label["jd_id"], label["resume_id"]) != (pair["jd_id"], pair["resume_id"]):
            raise ValueError(f"Label/pair mismatch: {pair_id}")
        if label["match_level"] not in {"1", "2", "3", "4", "5"}:
            raise ValueError(f"Invalid label: {pair_id}")
        if pair["split"] != "test":
            raise ValueError(f"Non-test pair: {pair_id}")
        per_jd[pair["jd_id"]].append(int(label["match_level"]))
    if len(per_jd) != 10 or any(Counter(levels) != Counter({1: 3, 2: 3, 3: 3, 4: 3, 5: 3}) for levels in per_jd.values()):
        raise ValueError("Expected ten JDs with three candidates per match level")


def build(args: argparse.Namespace) -> None:
    root = args.benchmark.resolve()
    labels = csv_rows(root / "labels/matching_labels.csv")
    pairs = csv_rows(root / "manifests/pair_manifest.csv")
    jd_rows = csv_rows(root / "manifests/jd_manifest.csv")
    resume_rows = csv_rows(root / "manifests/resume_manifest.csv")
    validate_labels(labels, pairs)
    jd_map = {row["jd_id"]: row for row in jd_rows}
    resume_map = {row["resume_id"]: row for row in resume_rows}
    if len(jd_map) != 10 or len(resume_map) != 69:
        raise ValueError("Expected 10 JD files and 69 unique resume records")
    import jsonschema
    gt_schema = json.loads((root / "schema/resume-gt.schema.json").read_text(encoding="utf-8"))
    from jsonschema import Draft202012Validator
    validator = Draft202012Validator(gt_schema)
    inputs = []
    for pair in pairs:
        jd_id, resume_id = pair["jd_id"], pair["resume_id"]
        if jd_id not in jd_map or resume_id not in resume_map:
            raise ValueError(f"Missing manifest ID: {pair['pair_id']}")
        jd_path = relative_file(root, jd_map[jd_id]["source_file"])
        resume_path = relative_file(root, resume_map[resume_id]["gt_json_file"])
        jd_text = jd_path.read_text(encoding="utf-8").strip()
        resume_json = json.loads(resume_path.read_text(encoding="utf-8"))
        validator.validate(resume_json)
        if not jd_text:
            raise ValueError(f"Empty JD: {jd_id}")
        inputs.append({"pair_id": pair["pair_id"], "jd_id": jd_id, "resume_id": resume_id,
                       "jd_text": jd_text, "resume_json": resume_json})
    # Verify that benchmark resumes are distinct from the current teacher split.
    selection = json.loads((root / "resumes/selection_manifest.json").read_text(encoding="utf-8"))
    selected = list(selection["records"])
    for group in selection.get("additional_selections", []):
        selected.extend(group["records"])
    selected_map = {row["benchmark_id"]: row["source_resume_id"] for row in selected}
    if len(selected) != 150 or set(selected_map) != set(resume_map):
        # The same benchmark resume can be used by multiple JDs, so only the
        # unique R_XXX IDs must match resume_manifest.
        raise ValueError("Selection and resume manifests disagree")
    teacher_ids = set()
    for name in ("train.jsonl", "validation.jsonl"):
        teacher_ids.update(row["resume_id"] for row in jsonl_rows(args.teacher / name))
    overlap = sorted(teacher_ids & set(selected_map.values()))
    if overlap:
        raise ValueError(f"Benchmark/teacher source-resume overlap: {overlap}")
    args.output.mkdir(parents=True, exist_ok=True)
    input_path = args.output / "inference_inputs.jsonl"
    if input_path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen inputs: {input_path}")
    with input_path.open("w", encoding="utf-8") as stream:
        for row in inputs:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {"pair_count": len(inputs), "jd_count": len(jd_map), "resume_count": len(resume_map),
              "label_distribution_per_jd": {str(level): 3 for level in range(1, 6)},
              "teacher_resume_overlap": overlap, "input_sha256": sha256(input_path),
              "label_sha256": sha256(root / "labels/matching_labels.csv"),
              "labels_sent_to_server": False, "input_mode": "GT JSON, not OCR",
              "caveat": "CSV labels are marked manual/final; this tool does not independently verify their provenance"}
    write_json(args.output / "input_manifest.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def preflight(args: argparse.Namespace) -> None:
    import qwen_matching_pilot as pilot
    inputs = jsonl_rows(args.input)
    if len(inputs) != 150 or len({row["pair_id"] for row in inputs}) != 150:
        raise ValueError("Inference file must contain 150 unique pairs")
    tokenizer = pilot.load_tokenizer(args.model)
    lengths = []
    for row in inputs:
        messages = prompt_messages(row, pilot.SYSTEM_PROMPT)
        count = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        lengths.append(count)
        if count > args.max_prompt_tokens:
            raise ValueError(f"Prompt too long for {row['pair_id']}: {count}")
    print(json.dumps({"pairs": len(inputs), "min_prompt_tokens": min(lengths),
                      "max_prompt_tokens": max(lengths), "mean_prompt_tokens": sum(lengths) / len(lengths),
                      "input_sha256": sha256(args.input)}, ensure_ascii=False), flush=True)


def prompt_messages(row: dict[str, Any], system_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Job description:\n" + row["jd_text"] + "\n\nStructured resume JSON:\n" +
         json.dumps(row["resume_json"], ensure_ascii=False, separators=(",", ":"))},
    ]


def infer(args: argparse.Namespace) -> None:
    import qwen_matching_pilot as pilot
    inputs = jsonl_rows(args.input)
    if len(inputs) != 150 or len({row["pair_id"] for row in inputs}) != 150:
        raise ValueError("Inference file must contain 150 unique pairs")
    if args.output.exists():
        existing = jsonl_rows(args.output)
    else:
        existing = []
    existing_ids = {row["pair_id"] for row in existing}
    if len(existing_ids) != len(existing) or not existing_ids.issubset({row["pair_id"] for row in inputs}):
        raise ValueError("Existing prediction file contains duplicate/foreign pairs")
    remaining = [row for row in inputs if row["pair_id"] not in existing_ids]
    print(f"INFER_START model={args.model} adapter={args.adapter} done={len(existing)} remaining={len(remaining)}", flush=True)
    if not remaining:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    pilot.selected_gpu_idle(args.device)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    tokenizer = pilot.load_tokenizer(args.model)
    model = pilot.model_load(args.model, args.adapter, torch)
    device = torch.device("cuda:0")
    model.to(device)
    model.generation_config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as stream:
        for index, row in enumerate(remaining, 1):
            messages = prompt_messages(row, pilot.SYSTEM_PROMPT)
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if len(ids) > args.max_prompt_tokens:
                raise ValueError(f"Prompt too long for {row['pair_id']}: {len(ids)}")
            input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
            started = time.time()
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                generated = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                           max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
            raw = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            parsed = pilot.extract_json(raw)
            score = parsed.get("overall_score") if isinstance(parsed, dict) else None
            score_valid = type(score) is int and 0 <= score <= 100
            result = {"pair_id": row["pair_id"], "jd_id": row["jd_id"], "resume_id": row["resume_id"],
                      "raw_output": raw, "prediction": parsed, "json_parseable": parsed is not None,
                      "schema_valid": pilot.validate_prediction(parsed),
                      "model_score": score if score_valid else None,
                      "prompt_tokens": len(ids), "latency_seconds": time.time() - started}
            stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            print(f"INFER {len(existing)+index}/150 pair={row['pair_id']} score={result['model_score']} "
                  f"json={result['json_parseable']} schema={result['schema_valid']} "
                  f"seconds={result['latency_seconds']:.1f}", flush=True)


def mean_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2
        for index in order[i:j]:
            result[index] = rank
        i = j
    return result


def spearman(gold: list[int], scores: list[float]) -> float:
    x, y = mean_ranks([float(value) for value in gold]), mean_ranks(scores)
    xbar, ybar = sum(x) / len(x), sum(y) / len(y)
    covariance = sum((a - xbar) * (b - ybar) for a, b in zip(x, y))
    xvar = sum((a - xbar) ** 2 for a in x)
    yvar = sum((b - ybar) ** 2 for b in y)
    return covariance / math.sqrt(xvar * yvar) if xvar and yvar else 0.0


def ndcg(gold: list[int], scores: list[float], k: int) -> float:
    n = len(gold)
    k = min(k, n)
    ideal = sum((2 ** grade - 1) / math.log2(position + 2)
                for position, grade in enumerate(sorted(gold, reverse=True)[:k]))
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    total = 0.0
    start = 0
    while start < n:
        end = start + 1
        while end < n and scores[order[end]] == scores[order[start]]:
            end += 1
        discount_sum = sum(1 / math.log2(position + 2) for position in range(start, min(end, k)))
        total += sum(2 ** gold[order[position]] - 1 for position in range(start, end)) * discount_sum / (end - start)
        start = end
    return total / ideal if ideal else 0.0


def pairwise_accuracy(gold: list[int], scores: list[float]) -> float:
    correct = total = 0
    for i in range(len(gold)):
        for j in range(i + 1, len(gold)):
            if gold[i] == gold[j]:
                continue
            total += 1
            if (gold[i] > gold[j] and scores[i] > scores[j]) or (gold[i] < gold[j] and scores[i] < scores[j]):
                correct += 1
    return correct / total


def metrics(gold: list[int], scores: list[float]) -> dict[str, float]:
    return {**{f"ndcg_at_{k}": ndcg(gold, scores, k) for k in (3, 5, 10, 15)},
            "pairwise_accuracy": pairwise_accuracy(gold, scores), "spearman": spearman(gold, scores)}


def score(args: argparse.Namespace) -> None:
    labels = csv_rows(args.benchmark / "labels/matching_labels.csv")
    pairs = csv_rows(args.benchmark / "manifests/pair_manifest.csv")
    validate_labels(labels, pairs)
    label_map = {row["pair_id"]: row for row in labels}
    per_model = {}
    for spec in args.prediction:
        name, path_text = spec.split("=", 1)
        predictions = jsonl_rows(Path(path_text))
        pred_map = {row["pair_id"]: row for row in predictions}
        if len(predictions) != 150 or len(pred_map) != 150 or set(pred_map) != set(label_map):
            raise ValueError(f"{name}: prediction IDs incomplete or duplicate")
        groups: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for pair_id, label in label_map.items():
            pred = pred_map[pair_id]
            if (pred["jd_id"], pred["resume_id"]) != (label["jd_id"], label["resume_id"]):
                raise ValueError(f"{name}: prediction identity mismatch: {pair_id}")
            groups[label["jd_id"]].append((int(label["match_level"]), pred))
        per_jd = {}
        for jd_id, records in sorted(groups.items()):
            gold = [record[0] for record in records]
            scores = [float(record[1]["model_score"]) if record[1]["model_score"] is not None else -math.inf
                      for record in records]
            strict_scores = [float(record[1]["model_score"]) if record[1]["schema_valid"] and record[1]["model_score"] is not None else -math.inf
                             for record in records]
            per_jd[jd_id] = {
                "score_available": sum(math.isfinite(value) for value in scores),
                "schema_valid": sum(record[1]["schema_valid"] for record in records),
                "score_ranking": metrics(gold, scores),
                "strict_schema_ranking": metrics(gold, strict_scores),
            }
        macro = {}
        for variant in ("score_ranking", "strict_schema_ranking"):
            macro[variant] = {key: sum(per_jd[jd][variant][key] for jd in per_jd) / len(per_jd)
                              for key in next(iter(per_jd.values()))[variant]}
        per_model[name] = {
            "prediction_sha256": sha256(Path(path_text)),
            "json_parse_count": sum(row["json_parseable"] for row in predictions),
            "schema_valid_count": sum(row["schema_valid"] for row in predictions),
            "score_available_count": sum(row["model_score"] is not None for row in predictions),
            "macro": macro, "per_jd": per_jd,
        }
    report = {"benchmark": "matching_benchmark_GT_JSON_150", "label_sha256": sha256(args.benchmark / "labels/matching_labels.csv"),
              "metric_definition": "EVALUATION_METRICS.md: gain=2^grade-1, tie-aware expected discount, macro over JDs",
              "primary": "macro score_ranking.ndcg_at_5", "strict_schema_ranking": "invalid Schema or missing score placed last",
              "models": per_model, "caveat": "Labels marked manual/final in CSV; provenance not independently audited"}
    write_json(args.output, report)
    print(json.dumps({name: {"counts": {k: value for k, value in model.items() if k.endswith("_count")},
                             "macro": model["macro"]} for name, model in per_model.items()}, ensure_ascii=False, indent=2))
    print(f"BENCHMARK_SCORE_OK report={args.output}", flush=True)


def self_test(_: argparse.Namespace) -> None:
    gold = [5, 4, 3, 2, 1]
    assert abs(ndcg(gold, [5, 4, 3, 2, 1], 5) - 1.0) < 1e-12
    assert pairwise_accuracy(gold, [5, 4, 3, 2, 1]) == 1.0
    assert abs(spearman(gold, [5, 4, 3, 2, 1]) - 1.0) < 1e-12
    assert abs(ndcg([5, 1], [0, 0], 1) - ((31 + 1) / 2 / 31)) < 1e-12
    assert pairwise_accuracy([5, 1], [0, 0]) == 0.0
    assert ndcg(gold, [1, 2, 3, 4, 5], 5) < 1.0
    print("SELF_TEST_OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    p.add_argument("--teacher", type=Path, default=Path(r"D:\resume-parser\data\qwen_matching_teacher_v2\pilot100"))
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.set_defaults(func=build)
    p = sub.add_parser("infer")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--max-prompt-tokens", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.set_defaults(func=infer)
    p = sub.add_parser("preflight")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--max-prompt-tokens", type=int, default=8192)
    p.set_defaults(func=preflight)
    p = sub.add_parser("score")
    p.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    p.add_argument("--prediction", action="append", required=True, help="name=path; may be repeated")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "benchmark_report.json")
    p.set_defaults(func=score)
    sub.add_parser("self-test").set_defaults(func=self_test)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
