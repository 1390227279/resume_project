#!/usr/bin/env python3
"""Score Qwen predictions against held-out teacher JDs (not human truth)."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from qwen_matching_benchmark_eval import metrics


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def grade(score):
    return max(1, min(5, (score - 1) // 20 + 1)) if score else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    predictions = read_jsonl(args.predictions)
    labels = read_jsonl(args.validation)
    by_pair = {row["pair_id"]: row for row in predictions}
    if args.expected_count is not None and len(labels) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} validation labels, got {len(labels)}")
    if not labels or len(predictions) != len(labels) or len(by_pair) != len(labels):
        raise ValueError("Predictions must contain exactly one row for every validation label")
    if set(by_pair) != {row["pair_id"] for row in labels}:
        raise ValueError("Prediction pair IDs differ from validation labels")
    groups = defaultdict(list)
    schema_valid = 0
    valid_absolute_errors = []
    for row in labels:
        prediction = by_pair[row["pair_id"]]
        if prediction["jd_id"] != row["jd_id"]:
            raise ValueError(f"JD mismatch: {row['pair_id']}")
        gold_score = row["target"]["ai_evaluation"]["overall_score"]
        if prediction["gold"]["overall_score"] != gold_score:
            raise ValueError(f"Gold score mismatch: {row['pair_id']}")
        valid = prediction["schema_valid"]
        schema_valid += valid
        model_score = prediction["prediction"]["overall_score"] if valid else -1
        if valid:
            valid_absolute_errors.append(abs(model_score - gold_score))
        groups[row["jd_id"]].append((grade(gold_score), model_score))
    per_jd = {}
    for jd, pairs in sorted(groups.items()):
        if len(pairs) < 2:
            raise ValueError(f"Need at least two pairs for ranking in {jd}")
        gold, scores = zip(*pairs)
        per_jd[jd] = metrics(list(gold), list(scores))
    names = list(next(iter(per_jd.values())))
    report = {
        "sample_count": len(labels),
        "jd_count": len(per_jd),
        "schema_valid_rate": schema_valid / len(labels),
        "score_mae_valid_only": sum(valid_absolute_errors) / len(valid_absolute_errors) if valid_absolute_errors else None,
        "ranking_invalid_policy": "invalid JSON/schema receives score -1 and ranks last",
        "macro": {key: sum(row[key] for row in per_jd.values()) / len(per_jd) for key in names},
        "per_jd": per_jd,
        "reference": "DeepSeek-generated teacher scores on held-out JD groups; not human ground truth or the 150-pair human benchmark",
        "predictions": str(args.predictions.resolve()),
        "validation": str(args.validation.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "per_jd"}, ensure_ascii=False, indent=2))
    print(f"VALIDATION_RANKING_OK output={args.output}")


if __name__ == "__main__":
    main()
