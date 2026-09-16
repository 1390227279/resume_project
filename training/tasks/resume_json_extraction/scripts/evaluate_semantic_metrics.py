#!/usr/bin/env python3
"""Evaluate saved resume predictions with strict and optional semantic metrics.

The script never runs model inference and never changes dataset or predictions.
It uses the project's existing deterministic evaluator for alignment and adds
BERTScore (when installed) only for free-text summary/description fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from metrics_v2 import (
    SECTION_FIELDS,
    SEMANTIC_FIELDS,
    evaluate_resume_v2,
    lexical_similarity,
    schema_valid_v2,
    summarize_records_v2,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any, force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"output exists; pass --force: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp, 0o600)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def build_bertscore_scorer(
    model_type: str,
    device: str,
    num_layers: int | None,
    rescale_with_baseline: bool,
    baseline_path: str | None,
) -> tuple[Callable[[str, str], float], dict[str, Any]]:
    try:
        import bert_score
        from bert_score import BERTScorer
    except ImportError as exc:
        raise RuntimeError(
            "BERTScore unavailable; install bert-score in resume_train or use --metric none"
        ) from exc
    model_name = Path(model_type).name
    if num_layers is None and model_name == "roberta-large":
        num_layers = 24
    if rescale_with_baseline and baseline_path is None and model_name == "roberta-large":
        candidate = (
            Path(bert_score.__file__).resolve().parent
            / "rescale_baseline"
            / "en"
            / "roberta-large.tsv"
        )
        if not candidate.is_file():
            raise RuntimeError(f"BERTScore English baseline is missing: {candidate}")
        baseline_path = str(candidate)
    options: dict[str, Any] = {
        "model_type": model_type,
        "lang": "en",
        "device": device,
        "rescale_with_baseline": rescale_with_baseline,
    }
    if num_layers is not None:
        options["num_layers"] = num_layers
    if baseline_path is not None:
        options["baseline_path"] = baseline_path
    scorer = BERTScorer(**options)

    def score(predicted: str, gold: str) -> float:
        _, _, f1 = scorer.score([predicted], [gold])
        return float(f1[0].detach().cpu())

    return score, {
        "metric": "bertscore_f1",
        "model": model_type,
        "device": device,
        "num_layers": num_layers,
        "rescale_with_baseline": rescale_with_baseline,
        "baseline_path": baseline_path,
    }


def build_bge_scorer(model_path: str, device: str) -> tuple[Callable[[str, str], float], dict[str, Any]]:
    try:
        import torch
        import torch.nn.functional as functional
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers/torch unavailable for local BGE evaluation") from exc
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()

    def score(predicted: str, gold: str) -> float:
        encoded = tokenizer(
            [predicted, gold],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            pooled = functional.normalize(pooled, p=2, dim=1)
            return float((pooled[0] * pooled[1]).sum().detach().cpu())

    return score, {"metric": "bge_cosine", "model": model_path, "device": device}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metric", choices=("bertscore", "bge_local", "none"), default="bertscore")
    parser.add_argument("--model-type", default="/root/resume/models/roberta-large")
    parser.add_argument("--num-layers", type=int)
    parser.add_argument(
        "--rescale-with-baseline",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--baseline-path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="BERTScore batch size for one aligned field (default: 4)",
    )
    parser.add_argument("--allow-unavailable", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    predictions_path = run_dir / "predictions.jsonl"
    rows = [json.loads(line) for line in predictions_path.open(encoding="utf-8") if line.strip()]
    targets = {
        row["sample_id"]: row.get("target")
        for row in (json.loads(line) for line in args.target_jsonl.open(encoding="utf-8") if line.strip())
    }

    scorer: Callable[[str, str], float] | None = None
    bert_scorer: Any | None = None
    metric_info: dict[str, Any] = {"requested": args.metric, "available": False}
    unavailable_reason: str | None = None
    if args.metric == "bertscore":
        try:
            import bert_score
            from bert_score import BERTScorer

            model_name = Path(args.model_type).name
            num_layers = args.num_layers
            baseline_path = args.baseline_path
            if num_layers is None and model_name == "roberta-large":
                num_layers = 24
            if (
                args.rescale_with_baseline
                and baseline_path is None
                and model_name == "roberta-large"
            ):
                candidate = (
                    Path(bert_score.__file__).resolve().parent
                    / "rescale_baseline"
                    / "en"
                    / "roberta-large.tsv"
                )
                if not candidate.is_file():
                    raise RuntimeError(
                        f"BERTScore English baseline is missing: {candidate}"
                    )
                baseline_path = str(candidate)
            options: dict[str, Any] = {
                "model_type": args.model_type,
                "lang": "en",
                "device": args.device,
                "rescale_with_baseline": args.rescale_with_baseline,
            }
            if num_layers is not None:
                options["num_layers"] = num_layers
            if baseline_path is not None:
                options["baseline_path"] = baseline_path
            bert_scorer = BERTScorer(**options)
            metric_info = {
                "metric": "bertscore_f1",
                "model": args.model_type,
                "device": args.device,
                "num_layers": num_layers,
                "rescale_with_baseline": args.rescale_with_baseline,
                "baseline_path": baseline_path,
                "available": True,
            }
        except (ImportError, RuntimeError) as exc:
            unavailable_reason = str(exc)
            if not args.allow_unavailable:
                raise
    elif args.metric == "bge_local":
        try:
            scorer, metric_info = build_bge_scorer(args.model_type, args.device)
            metric_info["available"] = True
        except RuntimeError as exc:
            unavailable_reason = str(exc)
            if not args.allow_unavailable:
                raise
    else:
        metric_info = {"requested": "none", "available": False}

    semantic_pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    semantic_values: dict[str, list[float]] = defaultdict(list)
    lexical_values: dict[str, list[float]] = defaultdict(list)
    evaluated = 0
    exact_success = 0
    skipped = []
    for row in rows:
        predicted = row.get("parsed_output")
        gold = targets.get(row.get("sample_id"))
        if not schema_valid_v2(predicted) or not schema_valid_v2(gold):
            skipped.append({"sample_id": row.get("sample_id"), "reason": row.get("error") or "schema_invalid"})
            continue
        evaluated += 1
        if predicted == gold:
            exact_success += 1
        result = evaluate_resume_v2(predicted, gold)
        for section, fields in SECTION_FIELDS.items():
            for field in fields:
                if field not in SEMANTIC_FIELDS:
                    continue
                key = f"{section}.{field}"
                for match in result[section]["alignment"]:
                    predicted_text = str(
                        predicted[section][match["predicted_index"]].get(field, "") or ""
                    ).strip()
                    gold_text = str(
                        gold[section][match["gold_index"]].get(field, "") or ""
                    ).strip()
                    semantic_pairs[key].append(
                        {
                            "sample_id": row.get("sample_id"),
                            "predicted": predicted_text,
                            "gold": gold_text,
                            "exact": predicted_text == gold_text,
                            "both_empty": not predicted_text and not gold_text,
                            "one_empty": bool(predicted_text) != bool(gold_text),
                        }
                    )
                    lexical_values[key].append(
                        lexical_similarity(predicted_text, gold_text)
                    )

    pair_category_counts: dict[str, dict[str, int]] = {}
    if bert_scorer is not None:
        for key, pairs in sorted(semantic_pairs.items()):
            values: list[float | None] = [None] * len(pairs)
            score_indexes = []
            candidates = []
            references = []
            for index, pair in enumerate(pairs):
                if pair["exact"] or pair["both_empty"]:
                    values[index] = 1.0
                elif pair["one_empty"]:
                    values[index] = 0.0
                else:
                    score_indexes.append(index)
                    candidates.append(pair["predicted"])
                    references.append(pair["gold"])
            if candidates:
                _, _, scores = bert_scorer.score(
                    candidates, references, batch_size=args.batch_size
                )
                for index, value in zip(
                    score_indexes, scores.detach().cpu().tolist()
                ):
                    values[index] = float(value)
            if any(value is None for value in values):
                raise AssertionError(f"unscored semantic pair remains for {key}")
            semantic_values[key].extend(float(value) for value in values)
            pair_category_counts[key] = {
                "aligned_pairs": len(pairs),
                "exact": sum(pair["exact"] for pair in pairs),
                "nonexact_nonempty": sum(
                    not pair["exact"] and not pair["one_empty"] for pair in pairs
                ),
                "both_empty": sum(pair["both_empty"] for pair in pairs),
                "one_empty": sum(pair["one_empty"] for pair in pairs),
            }
    elif scorer is not None:
        for key, pairs in sorted(semantic_pairs.items()):
            for pair in pairs:
                if pair["exact"] or pair["both_empty"]:
                    semantic_values[key].append(1.0)
                elif pair["one_empty"]:
                    semantic_values[key].append(0.0)
                else:
                    semantic_values[key].append(
                        float(scorer(pair["predicted"], pair["gold"]))
                    )
            pair_category_counts[key] = {
                "aligned_pairs": len(pairs),
                "exact": sum(pair["exact"] for pair in pairs),
                "nonexact_nonempty": sum(
                    not pair["exact"] and not pair["one_empty"] for pair in pairs
                ),
                "both_empty": sum(pair["both_empty"] for pair in pairs),
                "one_empty": sum(pair["one_empty"] for pair in pairs),
            }

    semantic_means = {
        key: sum(values) / len(values) if values else None
        for key, values in sorted(semantic_values.items())
    }
    lexical_means = {
        key: sum(values) / len(values) if values else None
        for key, values in sorted(lexical_values.items())
    }
    strict_summary = summarize_records_v2(rows)
    report = {
        "version": 2,
        "created_at": utc_now(),
        "run_dir": str(run_dir),
        "predictions_sha256": sha256_file(predictions_path),
        "target_jsonl": str(args.target_jsonl.resolve()),
        "sample_count": len(rows),
        "json_parse_rate": sum(bool(row.get("json_parse_ok")) for row in rows) / len(rows) if rows else 0.0,
        "schema_valid_rate": sum(bool(row.get("schema_valid")) for row in rows) / len(rows) if rows else 0.0,
        "complete_success_rate": exact_success / len(rows) if rows else 0.0,
        "structured_samples_evaluated": evaluated,
        "semantic_coverage_rate": evaluated / len(rows) if rows else 0.0,
        "metric_policy": {
            "basics.name_email_phone": "normalized_strict_match",
            "dates": "normalized_date_match",
            "organization_and_project_names": "strict_match_primary",
            "position_area_study_type": "strict_match_plus_bertscore",
            "work_summary_and_project_description": "bertscore_primary_lexical_auxiliary",
            "keywords": "normalized_set_precision_recall_f1",
            "json_structure": "json_parse_rate_plus_schema_valid_rate",
            "whole_resume": "complete_success_hallucination_truncation_repetition",
        },
        "semantic_aggregation": {
            "version": "aligned_field_pair_weighted_v2",
            "unit": "one_aligned_field_pair",
            "exact_text_score": 1.0,
            "both_empty_score": 1.0,
            "one_empty_score": 0.0,
            "nonexact_nonempty": "batch_bertscore",
            "note": "Schema-invalid samples remain excluded and are reported through semantic coverage.",
        },
        "threshold_calibration": {
            "status": "pending_human_labeled_pairs",
            "minimum_recommended_pairs": 100,
            "note": "Do not classify semantic correctness from an uncalibrated threshold.",
        },
        "strict_metrics": strict_summary,
        "semantic_metric": metric_info,
        "semantic_means": semantic_means,
        "lexical_means": lexical_means,
        "semantic_sample_counts": {key: len(values) for key, values in sorted(semantic_values.items())},
        "semantic_pair_category_counts": pair_category_counts,
        "skipped_samples": skipped,
    }
    if unavailable_reason:
        report["semantic_metric"]["unavailable_reason"] = unavailable_reason
    write_json(args.output.resolve(), report, args.force)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"output={args.output.resolve()}")
    print("SEMANTIC_METRICS_OK" if metric_info.get("available") else "SEMANTIC_METRICS_PENDING_DEPENDENCY")
    return 0 if metric_info.get("available") or args.allow_unavailable else 2


if __name__ == "__main__":
    raise SystemExit(main())
