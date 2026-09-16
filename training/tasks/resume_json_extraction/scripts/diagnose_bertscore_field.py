#!/usr/bin/env python3
"""Diagnose BERTScore for one aligned resume field without running inference."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from metrics_v2 import align_items, lexical_similarity, schema_valid_v2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target-jsonl", type=Path, required=True)
    parser.add_argument("--section", choices=("work", "education", "projects", "skills"), required=True)
    parser.add_argument("--field", required=True)
    parser.add_argument("--model-type", default="/root/resume/models/roberta-large")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def distribution(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": mean(values) if values else None,
        "median": median(values) if values else None,
        "minimum": min(values) if values else None,
        "p05": quantile(values, 0.05),
        "p10": quantile(values, 0.10),
        "p25": quantile(values, 0.25),
        "p75": quantile(values, 0.75),
        "p90": quantile(values, 0.90),
        "p95": quantile(values, 0.95),
        "maximum": max(values) if values else None,
    }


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


def build_scorer(model_type: str, device: str):
    import bert_score
    from bert_score import BERTScorer

    model_name = Path(model_type).name
    options: dict[str, Any] = {
        "model_type": model_type,
        "lang": "en",
        "device": device,
        "rescale_with_baseline": True,
    }
    baseline_path = None
    if model_name == "roberta-large":
        options["num_layers"] = 24
        candidate = (
            Path(bert_score.__file__).resolve().parent
            / "rescale_baseline"
            / "en"
            / "roberta-large.tsv"
        )
        if not candidate.is_file():
            raise RuntimeError(f"BERTScore baseline is missing: {candidate}")
        baseline_path = str(candidate)
        options["baseline_path"] = baseline_path
    return BERTScorer(**options), {
        "metric": "bertscore_f1",
        "model": model_type,
        "device": device,
        "num_layers": options.get("num_layers"),
        "rescale_with_baseline": True,
        "baseline_path": baseline_path,
    }


def main() -> int:
    args = parse_args()
    predictions_path = args.run_dir.resolve() / "predictions.jsonl"
    predictions = [
        json.loads(line)
        for line in predictions_path.open(encoding="utf-8")
        if line.strip()
    ]
    targets = {
        row["sample_id"]: row.get("target")
        for row in (
            json.loads(line)
            for line in args.target_jsonl.open(encoding="utf-8")
            if line.strip()
        )
    }

    pairs: list[dict[str, Any]] = []
    skipped_samples: list[dict[str, str]] = []
    for row in predictions:
        sample_id = str(row.get("sample_id"))
        predicted = row.get("parsed_output")
        gold = targets.get(sample_id)
        if not schema_valid_v2(predicted) or not schema_valid_v2(gold):
            skipped_samples.append(
                {"sample_id": sample_id, "reason": str(row.get("error") or "SCHEMA_INVALID")}
            )
            continue
        if args.field not in (predicted[args.section][0] if predicted[args.section] else {}) and predicted[args.section]:
            raise RuntimeError(f"field {args.field!r} is absent from section {args.section!r}")
        for predicted_index, gold_index, alignment_score in align_items(
            args.section, predicted[args.section], gold[args.section]
        ):
            predicted_text = str(predicted[args.section][predicted_index].get(args.field, "") or "").strip()
            gold_text = str(gold[args.section][gold_index].get(args.field, "") or "").strip()
            pairs.append(
                {
                    "sample_id": sample_id,
                    "predicted_index": predicted_index,
                    "gold_index": gold_index,
                    "alignment_score": alignment_score,
                    "predicted_chars": len(predicted_text),
                    "gold_chars": len(gold_text),
                    "both_empty": not predicted_text and not gold_text,
                    "one_empty": bool(predicted_text) != bool(gold_text),
                    "exact": predicted_text == gold_text,
                    "lexical_similarity": lexical_similarity(predicted_text, gold_text),
                    "predicted_text": predicted_text,
                    "gold_text": gold_text,
                }
            )

    scorer, metric_info = build_scorer(args.model_type, args.device)
    nonempty_indexes = [
        index for index, pair in enumerate(pairs) if not pair["both_empty"] and not pair["one_empty"]
    ]
    if nonempty_indexes:
        candidates = [pairs[index]["predicted_text"] for index in nonempty_indexes]
        references = [pairs[index]["gold_text"] for index in nonempty_indexes]
        _, _, scores = scorer.score(candidates, references, batch_size=args.batch_size)
        for index, score in zip(nonempty_indexes, scores.detach().cpu().tolist()):
            pairs[index]["bertscore_f1_raw"] = float(score)
    for pair in pairs:
        if pair["both_empty"]:
            pair["bertscore_f1_raw"] = 1.0
        elif pair["one_empty"]:
            pair["bertscore_f1_raw"] = 0.0
        # This is the proposed deterministic policy for future reports. It does
        # not alter non-exact semantic scores.
        pair["bertscore_f1_exact_shortcut"] = (
            1.0 if pair["exact"] else pair["bertscore_f1_raw"]
        )

    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        by_sample[pair["sample_id"]].append(pair)
    record_raw = [mean(pair["bertscore_f1_raw"] for pair in values) for values in by_sample.values()]
    record_shortcut = [
        mean(pair["bertscore_f1_exact_shortcut"] for pair in values)
        for values in by_sample.values()
    ]
    raw_scores = [pair["bertscore_f1_raw"] for pair in pairs]
    shortcut_scores = [pair["bertscore_f1_exact_shortcut"] for pair in pairs]
    exact_raw = [pair["bertscore_f1_raw"] for pair in pairs if pair["exact"]]
    nonexact_raw = [pair["bertscore_f1_raw"] for pair in pairs if not pair["exact"]]

    old_report_path = args.run_dir.resolve() / "semantic_metrics_bertscore.json"
    old_value = None
    if old_report_path.is_file():
        old_report = json.load(old_report_path.open(encoding="utf-8"))
        old_value = (old_report.get("semantic_means") or {}).get(f"{args.section}.{args.field}")

    worst_pairs = []
    for pair in sorted(pairs, key=lambda value: value["bertscore_f1_raw"])[:20]:
        worst_pairs.append(
            {
                key: value
                for key, value in pair.items()
                if key not in {"predicted_text", "gold_text"}
            }
            | {
                "predicted_preview": pair["predicted_text"][:300],
                "gold_preview": pair["gold_text"][:300],
            }
        )

    report = {
        "version": 1,
        "run_dir": str(args.run_dir.resolve()),
        "target_jsonl": str(args.target_jsonl.resolve()),
        "field": f"{args.section}.{args.field}",
        "metric": metric_info,
        "sample_count": len(predictions),
        "schema_valid_samples": len(predictions) - len(skipped_samples),
        "samples_with_aligned_pairs": len(by_sample),
        "aligned_pair_count": len(pairs),
        "pair_categories": {
            "exact": sum(pair["exact"] for pair in pairs),
            "nonexact": sum(not pair["exact"] for pair in pairs),
            "both_empty": sum(pair["both_empty"] for pair in pairs),
            "one_empty": sum(pair["one_empty"] for pair in pairs),
        },
        "old_record_weighted_mean": old_value,
        "recalculated": {
            "raw_bertscore_pair_weighted": distribution(raw_scores),
            "raw_bertscore_record_weighted": distribution(record_raw),
            "exact_shortcut_pair_weighted": distribution(shortcut_scores),
            "exact_shortcut_record_weighted": distribution(record_shortcut),
            "raw_exact_pairs": distribution(exact_raw),
            "raw_nonexact_pairs": distribution(nonexact_raw),
            "lexical_pair_weighted": distribution(
                [pair["lexical_similarity"] for pair in pairs]
            ),
        },
        "interpretation": {
            "raw": "BERTScore for every non-empty pair, including exact text pairs.",
            "exact_shortcut": "Exact normalized text is deterministically 1.0; only non-exact pairs use BERTScore.",
            "record_weighted": "Each resume has equal weight, matching the previous semantic report.",
            "pair_weighted": "Each aligned field pair has equal weight.",
        },
        "skipped_samples": skipped_samples,
        "worst_pairs": worst_pairs,
    }
    write_json(args.output.resolve(), report, args.force)
    print(json.dumps({
        "field": report["field"],
        "aligned_pair_count": report["aligned_pair_count"],
        "pair_categories": report["pair_categories"],
        "old_record_weighted_mean": old_value,
        "raw_pair_weighted_mean": report["recalculated"]["raw_bertscore_pair_weighted"]["mean"],
        "raw_record_weighted_mean": report["recalculated"]["raw_bertscore_record_weighted"]["mean"],
        "exact_shortcut_pair_weighted_mean": report["recalculated"]["exact_shortcut_pair_weighted"]["mean"],
        "exact_shortcut_record_weighted_mean": report["recalculated"]["exact_shortcut_record_weighted"]["mean"],
        "raw_exact_pairs_mean": report["recalculated"]["raw_exact_pairs"]["mean"],
        "raw_nonexact_pairs_mean": report["recalculated"]["raw_nonexact_pairs"]["mean"],
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, indent=2))
    print("BERTSCORE_FIELD_DIAGNOSTIC_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
