#!/usr/bin/env python3
"""Evaluate tie-aware ranking metrics for a fixed JD-resume prediction file."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_KS = (3, 5, 10, 15)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def tie_equal(left: float | None, right: float | None, eps: float) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(left - right) <= eps


def score_value(row: dict[str, str]) -> float | None:
    raw = (row.get("model_score") or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def gain(relevance: int) -> float:
    return float(2**relevance - 1)


def sorted_groups(
    records: list[dict[str, Any]],
    eps: float,
) -> list[list[dict[str, Any]]]:
    ordered = sorted(
        records,
        key=lambda row: (
            row["score"] is not None,
            row["score"] if row["score"] is not None else float("-inf"),
        ),
        reverse=True,
    )
    groups: list[list[dict[str, Any]]] = []
    for record in ordered:
        if not groups or not tie_equal(groups[-1][0]["score"], record["score"], eps):
            groups.append([record])
        else:
            groups[-1].append(record)
    return groups


def dcg_ideal(grades: list[int], k: int) -> float:
    return sum(
        gain(relevance) / math.log2(position + 2)
        for position, relevance in enumerate(sorted(grades, reverse=True)[:k])
    )


def ndcg_tie_aware(records: list[dict[str, Any]], k: int, eps: float) -> float:
    groups = sorted_groups(records, eps)
    actual = 0.0
    position = 1
    for group in groups:
        size = len(group)
        end = position + size - 1
        if position <= k:
            discount_sum = sum(
                1.0 / math.log2(index + 1)
                for index in range(position, min(end, k) + 1)
            )
            actual += sum(gain(row["grade"]) for row in group) * discount_sum / size
        position = end + 1
    ideal = dcg_ideal([row["grade"] for row in records], k)
    return actual / ideal if ideal else 0.0


def average_ranks(
    records: list[dict[str, Any]],
    value_key: str,
    eps: float,
) -> list[float]:
    ordered = sorted(
        records,
        key=lambda row: (
            row[value_key] is not None,
            row[value_key] if row[value_key] is not None else float("-inf"),
        ),
        reverse=True,
    )
    ranks: dict[int, float] = {}
    position = 1
    index = 0
    while index < len(ordered):
        group = [ordered[index]]
        index += 1
        while index < len(ordered) and tie_equal(
            group[0][value_key], ordered[index][value_key], eps
        ):
            group.append(ordered[index])
            index += 1
        average = (position + position + len(group) - 1) / 2.0
        for row in group:
            ranks[id(row)] = average
        position += len(group)
    return [ranks[id(row)] for row in records]


def spearman(
    records: list[dict[str, Any]], eps: float, gold_key: str = "grade"
) -> float | None:
    if len(records) < 2 or all(row["score"] is None for row in records):
        return None
    predicted = average_ranks(records, "score", eps)
    gold = average_ranks(records, gold_key, 0.0)
    mean_predicted = mean(predicted)
    mean_gold = mean(gold)
    numerator = sum(
        (left - mean_predicted) * (right - mean_gold)
        for left, right in zip(predicted, gold)
    )
    denominator_left = math.sqrt(
        sum((value - mean_predicted) ** 2 for value in predicted)
    )
    denominator_right = math.sqrt(
        sum((value - mean_gold) ** 2 for value in gold)
    )
    if denominator_left == 0.0 or denominator_right == 0.0:
        return None
    return numerator / (denominator_left * denominator_right)


def pairwise_accuracy(
    records: list[dict[str, Any]], eps: float, gold_key: str = "grade"
) -> tuple[float | None, int, int]:
    total = 0
    correct = 0
    for left, right in itertools.combinations(records, 2):
        if left[gold_key] == right[gold_key]:
            continue
        total += 1
        left_score = left["score"] if left["score"] is not None else float("-inf")
        right_score = right["score"] if right["score"] is not None else float("-inf")
        if abs(left_score - right_score) <= eps:
            continue
        if (left[gold_key] - right[gold_key]) * (left_score - right_score) > 0:
            correct += 1
    return (correct / total if total else None, correct, total)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=Path("/root/resume/data/matching_benchmark"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tie-eps", type=float, default=1e-6)
    parser.add_argument("--condition", default="")
    args = parser.parse_args()

    pairs = read_csv(args.benchmark_root / "manifests/pair_manifest.csv")
    labels = read_csv(args.benchmark_root / "labels/matching_labels.csv")
    predictions = read_csv(args.predictions)
    label_map = {
        (row["jd_id"], row["resume_id"], row["pair_id"]): row
        for row in labels
    }
    pair_map = {
        (row["jd_id"], row["resume_id"], row["pair_id"]): row
        for row in pairs
    }
    if set(label_map) != set(pair_map):
        raise RuntimeError("pair_manifest and labels keys differ")

    prediction_map: dict[tuple[str, str], dict[str, str]] = {}
    for row in predictions:
        key = (row.get("jd_id", ""), row.get("resume_id", ""))
        if key in prediction_map:
            raise RuntimeError(f"duplicate prediction key: {key}")
        prediction_map[key] = row
    expected_keys = {(row["jd_id"], row["resume_id"]) for row in pairs}
    if set(prediction_map) != expected_keys:
        missing = sorted(expected_keys - set(prediction_map))
        extra = sorted(set(prediction_map) - expected_keys)
        raise RuntimeError(f"prediction key mismatch; missing={missing[:5]} extra={extra[:5]}")

    records_by_jd: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        key = (pair["jd_id"], pair["resume_id"])
        label = label_map[(pair["jd_id"], pair["resume_id"], pair["pair_id"])]
        try:
            grade = int(label["match_level"])
            target_score = float(label["overall_score"])
        except ValueError as exc:
            raise RuntimeError(f"invalid match_level/overall_score for {key}") from exc
        prediction = prediction_map[key]
        records_by_jd[pair["jd_id"]].append(
            {
                "jd_id": pair["jd_id"],
                "resume_id": pair["resume_id"],
                "grade": grade,
                "target_score": target_score,
                "score": score_value(prediction),
                "status": prediction.get("status", ""),
            }
        )

    per_jd: dict[str, Any] = {}
    for jd_id, records in sorted(records_by_jd.items()):
        pairwise, correct, total = pairwise_accuracy(records, args.tie_eps)
        score_pairwise, score_correct, score_total = pairwise_accuracy(
            records, args.tie_eps, "target_score"
        )
        per_jd[jd_id] = {
            "candidate_count": len(records),
            "valid_score_count": sum(row["score"] is not None for row in records),
            "ndcg": {
                f"ndcg@{k}": ndcg_tie_aware(records, k, args.tie_eps)
                for k in DEFAULT_KS
            },
            "spearman": spearman(records, args.tie_eps),
            "pairwise_accuracy": pairwise,
            "pairwise_correct": correct,
            "pairwise_total": total,
            "target_score_spearman": spearman(records, args.tie_eps, "target_score"),
            "target_score_pairwise_accuracy": score_pairwise,
            "target_score_pairwise_correct": score_correct,
            "target_score_pairwise_total": score_total,
        }

    def macro(metric: str) -> float | None:
        values = [
            value[metric]
            for value in per_jd.values()
            if value[metric] is not None
        ]
        return mean(values) if values else None

    macro_ndcg = {
        f"ndcg@{k}": mean(
            value["ndcg"][f"ndcg@{k}"] for value in per_jd.values()
        )
        for k in DEFAULT_KS
    }
    report = {
        "metrics_version": "matching_ranking_tie_aware_v1",
        "condition": args.condition or (predictions[0].get("condition") if predictions else ""),
        "prediction_file": str(args.predictions.resolve()),
        "benchmark_root": str(args.benchmark_root.resolve()),
        "sample_count": len(pairs),
        "jd_count": len(per_jd),
        "tie_eps": args.tie_eps,
        "per_jd": per_jd,
        "macro": {
            "ndcg": macro_ndcg,
            "spearman": macro("spearman"),
            "pairwise_accuracy": macro("pairwise_accuracy"),
            "target_score_spearman": macro("target_score_spearman"),
            "target_score_pairwise_accuracy": macro("target_score_pairwise_accuracy"),
        },
        "direction": "higher_is_better",
        "predicted_grade_metrics": {
            "status": "not_calculated",
            "reason": "thresholds t1..t4 are not calibrated in v1",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"report={args.output}")
    print("MATCHING_RANKING_EVALUATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
