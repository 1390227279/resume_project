#!/usr/bin/env python3
"""Hybrid metrics for ParsedResume v2.

Structured facts use normalized exact/regex matching. Repeated list sections
are aligned before fields are scored. Free-text summaries expose an optional
semantic scorer hook (for example BLEURT) without making the training runtime
depend on TensorFlow.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Callable, Iterable


TOP_FIELDS = ("basics", "work", "education", "projects", "skills")
BASICS_FIELDS = ("name", "label", "email", "phone")
SECTION_FIELDS = {
    "work": ("name", "position", "startDate", "endDate", "summary"),
    "education": ("institution", "area", "studyType", "startDate", "endDate"),
    "projects": ("name", "description", "startDate", "endDate", "keywords"),
    "skills": ("name", "keywords"),
}
LIST_FIELDS = {"keywords"}
DATE_FIELDS = {"startDate", "endDate"}
SUMMARY_FIELDS = {"summary", "description"}
SEMANTIC_FIELDS = SUMMARY_FIELDS | {"position", "area", "studyType"}
MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7,
    "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
    "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
SemanticScorer = Callable[[str, str], float]


@dataclass(frozen=True)
class ParsedPredictionV2:
    value: dict[str, Any] | None
    json_parse_ok: bool
    schema_valid: bool
    error: str | None = None


def normalize_resume_shape_v2(value: Any) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Safely normalize a parsed object to v2 shape without inventing facts.

    Only container/type repairs, missing empty values, and extra-field removal are
    allowed. Existing string content is never rewritten or moved between sections.
    """
    if not isinstance(value, dict):
        return None, {}
    actions: Counter[str] = Counter()

    raw_basics = value.get("basics")
    if not isinstance(raw_basics, dict):
        raw_basics = {}
        actions["replace_invalid_basics"] += 1
    basics: dict[str, str] = {}
    for field in BASICS_FIELDS:
        raw = raw_basics.get(field, "")
        if isinstance(raw, str):
            basics[field] = raw
        else:
            basics[field] = ""
            actions["replace_invalid_scalar"] += 1
        if field not in raw_basics:
            actions["fill_missing_scalar"] += 1
    actions["drop_extra_field"] += len(set(raw_basics) - set(BASICS_FIELDS))

    normalized: dict[str, Any] = {"basics": basics}
    for section, fields in SECTION_FIELDS.items():
        raw_items = value.get(section, [])
        if isinstance(raw_items, dict):
            raw_items = [raw_items]
            actions["wrap_section_object"] += 1
        elif not isinstance(raw_items, list):
            raw_items = []
            actions["replace_invalid_section"] += 1
        items = []
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                actions["drop_invalid_item"] += 1
                continue
            item: dict[str, Any] = {}
            for field in fields:
                raw = raw_item.get(field, [] if field in LIST_FIELDS else "")
                if field in LIST_FIELDS:
                    if isinstance(raw, list):
                        item[field] = [part for part in raw if isinstance(part, str)]
                        actions["drop_invalid_keyword"] += sum(
                            not isinstance(part, str) for part in raw
                        )
                    elif isinstance(raw, str):
                        item[field] = [raw] if raw else []
                        actions["wrap_keyword_string"] += 1
                    else:
                        item[field] = []
                        actions["replace_invalid_keywords"] += 1
                elif isinstance(raw, str):
                    item[field] = raw
                else:
                    item[field] = ""
                    actions["replace_invalid_scalar"] += 1
                if field not in raw_item:
                    actions["fill_missing_list" if field in LIST_FIELDS else "fill_missing_scalar"] += 1
            actions["drop_extra_field"] += len(set(raw_item) - set(fields))
            items.append(item)
        normalized[section] = items
        if section not in value:
            actions["fill_missing_section"] += 1
    actions["drop_extra_field"] += len(set(value) - set(TOP_FIELDS))
    if not schema_valid_v2(normalized):
        raise AssertionError("safe v2 normalization produced an invalid schema")
    return normalized, {key: count for key, count in sorted(actions.items()) if count}


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    index = text.find("{")
    if index < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[index:])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def repair_incomplete_json_object(text: str) -> tuple[dict[str, Any] | None, str]:
    """Close only an unfinished JSON string/container suffix.

    The generated prefix is never rewritten, deleted, or reordered. The repair
    therefore cannot fix semantic errors, wrong keys, or malformed content in
    the middle of the output.
    """
    if extract_first_json_object(text) is not None:
        return None, ""
    start = text.find("{")
    if start < 0:
        return None, ""
    candidate = text[start:]
    stack: list[str] = []
    in_string = False
    escaped = False
    for char in candidate:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            expected = "{" if char == "}" else "["
            if not stack or stack[-1] != expected:
                return None, ""
            stack.pop()
    if not stack and not in_string:
        return None, ""
    suffix = ""
    if in_string:
        suffix += '\\"' if escaped else '"'
    suffix += "".join("}" if opener == "{" else "]" for opener in reversed(stack))
    try:
        value, _ = json.JSONDecoder().raw_decode(candidate + suffix)
    except json.JSONDecodeError:
        return None, ""
    return (value, suffix) if isinstance(value, dict) else (None, "")


def _exact_keys(value: Any, fields: Iterable[str]) -> bool:
    return isinstance(value, dict) and set(value) == set(fields)


def schema_valid_v2(value: Any) -> bool:
    if not _exact_keys(value, TOP_FIELDS):
        return False
    if not _exact_keys(value["basics"], BASICS_FIELDS):
        return False
    if not all(isinstance(value["basics"][field], str) for field in BASICS_FIELDS):
        return False
    for section, fields in SECTION_FIELDS.items():
        items = value[section]
        if not isinstance(items, list):
            return False
        for item in items:
            if not _exact_keys(item, fields):
                return False
            for field in fields:
                field_value = item[field]
                if field in LIST_FIELDS:
                    if not isinstance(field_value, list) or not all(
                        isinstance(part, str) for part in field_value
                    ):
                        return False
                elif not isinstance(field_value, str):
                    return False
    return True


def parse_prediction_v2(text: str) -> ParsedPredictionV2:
    if not isinstance(text, str) or not text.strip():
        return ParsedPredictionV2(None, False, False, "EMPTY_OUTPUT")
    value = extract_first_json_object(text)
    if value is None:
        return ParsedPredictionV2(None, False, False, "JSON_NOT_FOUND")
    if not schema_valid_v2(value):
        return ParsedPredictionV2(value, True, False, "SCHEMA_INVALID")
    return ParsedPredictionV2(value, True, True)


def normalize_text(value: Any) -> str:
    value = str(value or "").casefold().strip()
    value = re.sub(r"[\u2010-\u2015]", "-", value)
    value = re.sub(r"\s+", " ", value)
    return value


def normalize_email(value: Any) -> str:
    return re.sub(r"\s+", "", normalize_text(value))


def normalize_phone(value: Any) -> str:
    digits = re.sub(r"\D", "", str(value or ""))
    return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits


def normalize_date(value: Any) -> tuple[int | None, int | None, int | None, str]:
    raw = normalize_text(value)
    if not raw:
        return None, None, None, "empty"
    if raw in {"present", "current", "now"}:
        return None, None, None, "present"
    month_match = re.search(
        r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?\s+(19\d{2}|20\d{2})\b",
        raw,
    )
    if month_match:
        return int(month_match.group(2)), MONTHS[month_match.group(1)], None, "date"
    numeric = re.search(r"\b(19\d{2}|20\d{2})(?:[-/.](\d{1,2}))?(?:[-/.](\d{1,2}))?\b", raw)
    if numeric:
        year = int(numeric.group(1))
        month = int(numeric.group(2)) if numeric.group(2) else None
        day = int(numeric.group(3)) if numeric.group(3) else None
        if month is not None and not 1 <= month <= 12:
            return None, None, None, raw
        if day is not None and not 1 <= day <= 31:
            return None, None, None, raw
        return year, month, day, "date"
    return None, None, None, raw


def date_equal(predicted: Any, gold: Any) -> bool:
    """Normalize formats but preserve the reference's visible date precision."""
    return normalize_date(predicted) == normalize_date(gold)


def token_set(value: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9+#.]+", normalize_text(value)))


def lexical_similarity(left: Any, right: Any) -> float:
    left_text = normalize_text(left)
    right_text = normalize_text(right)
    if not left_text or not right_text:
        return float(left_text == right_text)
    if left_text == right_text:
        return 1.0
    left_tokens = token_set(left_text)
    right_tokens = token_set(right_text)
    union = left_tokens | right_tokens
    jaccard = len(left_tokens & right_tokens) / len(union) if union else 0.0
    sequence = SequenceMatcher(None, left_text, right_text, autojunk=False).ratio()
    return max(jaccard, sequence)


def set_prf(predicted: Iterable[Any], gold: Iterable[Any]) -> dict[str, float | int]:
    predicted_set = {normalize_text(item) for item in predicted if normalize_text(item)}
    gold_set = {normalize_text(item) for item in gold if normalize_text(item)}
    true_positive = len(predicted_set & gold_set)
    precision = true_positive / len(predicted_set) if predicted_set else float(not gold_set)
    recall = true_positive / len(gold_set) if gold_set else float(not predicted_set)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": true_positive,
        "predicted_count": len(predicted_set),
        "gold_count": len(gold_set),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _anchor_fields(section: str) -> tuple[str, ...]:
    return {
        "work": ("name", "position", "startDate", "endDate"),
        "education": ("institution", "area", "studyType", "startDate", "endDate"),
        "projects": ("name", "description", "startDate", "endDate"),
        "skills": ("name",),
    }[section]


def _pair_alignment_score(section: str, predicted: dict[str, Any], gold: dict[str, Any]) -> float:
    anchors = _anchor_fields(section)
    predicted_text = [predicted.get(field, "") for field in anchors if field not in DATE_FIELDS]
    gold_text = [gold.get(field, "") for field in anchors if field not in DATE_FIELDS]
    cross_text_score = max(
        (lexical_similarity(left, right) for left in predicted_text for right in gold_text),
        default=0.0,
    )
    date_scores = [
        float(date_equal(predicted.get(field, ""), gold.get(field, "")))
        for field in anchors
        if field in DATE_FIELDS and (predicted.get(field) or gold.get(field))
    ]
    date_score = sum(date_scores) / len(date_scores) if date_scores else 0.0
    if section == "skills":
        return cross_text_score
    return 0.75 * cross_text_score + 0.25 * date_score


def align_items(
    section: str,
    predicted: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    threshold: float = 0.45,
) -> list[tuple[int, int, float]]:
    """Maximum-score one-to-one alignment for short resume item lists."""
    if not predicted or not gold:
        return []
    scores = [
        [_pair_alignment_score(section, predicted_item, gold_item) for gold_item in gold]
        for predicted_item in predicted
    ]
    if len(gold) > 18:
        candidates = sorted(
            (-score, pi, gi)
            for pi, row in enumerate(scores)
            for gi, score in enumerate(row)
            if score >= threshold
        )
        result, used_p, used_g = [], set(), set()
        for negative, pi, gi in candidates:
            if pi not in used_p and gi not in used_g:
                used_p.add(pi); used_g.add(gi); result.append((pi, gi, -negative))
        return sorted(result, key=lambda item: item[1])

    @lru_cache(maxsize=None)
    def best(predicted_index: int, used_gold_mask: int) -> tuple[float, tuple[tuple[int, int, float], ...]]:
        if predicted_index >= len(predicted):
            return 0.0, ()
        best_score, best_pairs = best(predicted_index + 1, used_gold_mask)
        for gold_index, score in enumerate(scores[predicted_index]):
            if score < threshold or used_gold_mask & (1 << gold_index):
                continue
            tail_score, tail_pairs = best(predicted_index + 1, used_gold_mask | (1 << gold_index))
            candidate_score = score + tail_score
            if candidate_score > best_score:
                best_score = candidate_score
                best_pairs = ((predicted_index, gold_index, score),) + tail_pairs
        return best_score, best_pairs

    return sorted(best(0, 0)[1], key=lambda item: item[1])


def scalar_equal(field: str, predicted: Any, gold: Any) -> bool:
    if field == "email":
        return normalize_email(predicted) == normalize_email(gold)
    if field == "phone":
        return normalize_phone(predicted) == normalize_phone(gold)
    if field in DATE_FIELDS:
        return date_equal(predicted, gold)
    return normalize_text(predicted) == normalize_text(gold)


def evaluate_section(
    section: str,
    predicted: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    semantic_scorer: SemanticScorer | None = None,
) -> dict[str, Any]:
    matches = align_items(section, predicted, gold)
    matched = len(matches)
    precision = matched / len(predicted) if predicted else float(not gold)
    recall = matched / len(gold) if gold else float(not predicted)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    field_scores: dict[str, Any] = {}
    for field in SECTION_FIELDS[section]:
        if field in LIST_FIELDS:
            aggregate_predicted = []
            aggregate_gold = []
            for pi, gi, _ in matches:
                aggregate_predicted.extend(predicted[pi][field])
                aggregate_gold.extend(gold[gi][field])
            field_scores[field] = set_prf(aggregate_predicted, aggregate_gold)
        elif field in SUMMARY_FIELDS:
            lexical = [lexical_similarity(predicted[pi][field], gold[gi][field]) for pi, gi, _ in matches]
            semantic = (
                [float(semantic_scorer(predicted[pi][field], gold[gi][field])) for pi, gi, _ in matches]
                if semantic_scorer else []
            )
            field_scores[field] = {
                "lexical_mean": sum(lexical) / len(lexical) if lexical else 0.0,
                "semantic_mean": sum(semantic) / len(semantic) if semantic else None,
                "semantic_metric": "external_optional",
            }
        elif field in SEMANTIC_FIELDS:
            lexical = [lexical_similarity(predicted[pi][field], gold[gi][field]) for pi, gi, _ in matches]
            semantic = (
                [float(semantic_scorer(predicted[pi][field], gold[gi][field])) for pi, gi, _ in matches]
                if semantic_scorer else []
            )
            correct = sum(scalar_equal(field, predicted[pi][field], gold[gi][field]) for pi, gi, _ in matches)
            field_scores[field] = {
                "correct": correct,
                "gold_total": len(gold),
                "accuracy": correct / len(gold) if gold else 1.0,
                "lexical_mean": sum(lexical) / len(lexical) if lexical else 0.0,
                "semantic_mean": sum(semantic) / len(semantic) if semantic else None,
                "semantic_metric": "external_optional",
            }
        else:
            correct = sum(scalar_equal(field, predicted[pi][field], gold[gi][field]) for pi, gi, _ in matches)
            field_scores[field] = {
                "correct": correct,
                "gold_total": len(gold),
                "accuracy": correct / len(gold) if gold else 1.0,
            }
    swaps = 0
    if section == "work":
        swaps = sum(
            normalize_text(predicted[pi]["name"]) == normalize_text(gold[gi]["position"])
            and normalize_text(predicted[pi]["position"]) == normalize_text(gold[gi]["name"])
            for pi, gi, _ in matches
        )
    return {
        "predicted_items": len(predicted),
        "gold_items": len(gold),
        "matched_items": matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "unmatched_predicted": len(predicted) - matched,
        "unmatched_gold": len(gold) - matched,
        "cross_field_swaps": swaps,
        "alignment": [
            {"predicted_index": pi, "gold_index": gi, "score": round(score, 6)}
            for pi, gi, score in matches
        ],
        "fields": field_scores,
    }


def evaluate_resume_v2(
    predicted: dict[str, Any],
    gold: dict[str, Any],
    semantic_scorer: SemanticScorer | None = None,
) -> dict[str, Any]:
    if not schema_valid_v2(predicted) or not schema_valid_v2(gold):
        raise ValueError("predicted and gold values must both satisfy ParsedResume v2")
    basics = {
        field: scalar_equal(field, predicted["basics"][field], gold["basics"][field])
        for field in BASICS_FIELDS
    }
    sections = {
        section: evaluate_section(section, predicted[section], gold[section], semantic_scorer)
        for section in SECTION_FIELDS
    }
    predicted_items = sum(section["predicted_items"] for section in sections.values())
    hallucinated_items = sum(section["unmatched_predicted"] for section in sections.values())
    return {
        "basics": {
            "field_match": basics,
            "accuracy": sum(basics.values()) / len(basics),
        },
        **sections,
        "hallucination_rate": hallucinated_items / predicted_items if predicted_items else 0.0,
        "complete_exact_success": predicted == gold,
    }


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def summarize_records_v2(
    records: list[dict[str, Any]], *, include_safe_normalization: bool = True
) -> dict[str, Any]:
    """Aggregate v2 per-sample evaluations while retaining operational rates."""
    total = len(records)
    valid_evaluations = [
        record["counts"]
        for record in records
        if record.get("schema_valid") and isinstance(record.get("counts"), dict)
    ]
    summary: dict[str, Any] = {
        "sample_count": total,
        "json_parse_rate": _ratio(sum(bool(r.get("json_parse_ok")) for r in records), total),
        "schema_valid_rate": _ratio(sum(bool(r.get("schema_valid")) for r in records), total),
        "basics_field_accuracy": _ratio(
            sum(evaluation["basics"]["accuracy"] for evaluation in valid_evaluations),
            len(valid_evaluations),
        ),
    }
    hallucinated_items = 0
    predicted_items = 0
    for section in SECTION_FIELDS:
        evaluations = [evaluation[section] for evaluation in valid_evaluations]
        matched = sum(value["matched_items"] for value in evaluations)
        predicted = sum(value["predicted_items"] for value in evaluations)
        gold = sum(value["gold_items"] for value in evaluations)
        precision = _ratio(matched, predicted)
        recall = _ratio(matched, gold)
        fields: dict[str, Any] = {}
        for field in SECTION_FIELDS[section]:
            values = [value["fields"][field] for value in evaluations]
            if field in LIST_FIELDS:
                true_positive = sum(value["true_positive"] for value in values)
                predicted_count = sum(value["predicted_count"] for value in values)
                gold_count = sum(value["gold_count"] for value in values)
                field_precision = _ratio(true_positive, predicted_count)
                field_recall = _ratio(true_positive, gold_count)
                fields[field] = {
                    "precision": field_precision,
                    "recall": field_recall,
                    "f1": _ratio(2 * field_precision * field_recall, field_precision + field_recall),
                }
            elif field in SUMMARY_FIELDS:
                weights = [value["matched_items"] for value in evaluations]
                fields[field] = {
                    "lexical_mean": _ratio(
                        sum(item["lexical_mean"] * weight for item, weight in zip(values, weights)),
                        sum(weights),
                    ),
                    "semantic_mean": None,
                    "semantic_metric": "external_optional",
                }
            else:
                correct = sum(value["correct"] for value in values)
                gold_total = sum(value["gold_total"] for value in values)
                fields[field] = {
                    "correct": correct,
                    "gold_total": gold_total,
                    "accuracy": _ratio(correct, gold_total),
                }
        summary[section] = {
            "precision": precision,
            "recall": recall,
            "f1": _ratio(2 * precision * recall, precision + recall),
            "matched_items": matched,
            "predicted_items": predicted,
            "gold_items": gold,
            "cross_field_swaps": sum(value["cross_field_swaps"] for value in evaluations),
            "fields": fields,
        }
        hallucinated_items += sum(value["unmatched_predicted"] for value in evaluations)
        predicted_items += predicted
    summary.update(
        {
            "hallucination_rate": (
                _ratio(hallucinated_items, predicted_items) if predicted_items else None
            ),
            "structured_samples_evaluated": len(valid_evaluations),
            "complete_success_rate": _ratio(
                sum(bool(value["complete_exact_success"]) for value in valid_evaluations), total
            ),
            "empty_output_rate": _ratio(
                sum(not str(record.get("raw_output") or "").strip() for record in records), total
            ),
            "truncation_rate": _ratio(sum(bool(r.get("truncated")) for r in records), total),
            "repetitive_output_rate": _ratio(
                sum(bool(r.get("repetitive_output")) for r in records), total
            ),
            "latency_seconds_mean": _ratio(
                sum(float(r.get("latency_seconds") or 0.0) for r in records), total
            ),
            "latency_seconds_max": max(
                (float(r.get("latency_seconds") or 0.0) for r in records), default=0.0
            ),
            "peak_gpu_memory_mb": max(
                (float(r.get("peak_gpu_memory_mb") or 0.0) for r in records), default=0.0
            ),
            "failure_counts": {
                error: sum(str(r.get("error") or "") == error for r in records)
                for error in sorted({str(r.get("error")) for r in records if r.get("error")})
            },
            "metrics_version": "resume_v2_structured_v1",
        }
    )
    coverage = _ratio(len(valid_evaluations), total)
    summary["conditional_metrics"] = {
        "schema_covered_samples": len(valid_evaluations),
        "schema_coverage": coverage,
        "basics_field_accuracy": summary["basics_field_accuracy"],
        **{section: {"f1": summary[section]["f1"]} for section in SECTION_FIELDS},
    }
    summary["coverage_adjusted_metrics"] = {
        "method": "conditional_metric_times_schema_coverage_v1",
        "basics_field_accuracy": summary["basics_field_accuracy"] * coverage,
        **{
            section: {"f1": summary[section]["f1"] * coverage}
            for section in SECTION_FIELDS
        },
    }

    if include_safe_normalization and any(record.get("safe_counts") for record in records):
        safe_records = [
            {
                **record,
                "json_parse_ok": bool(
                    record.get("json_parse_ok") or record.get("json_suffix_repair_applied")
                ),
                "schema_valid": bool(record.get("safe_schema_valid")),
                "counts": record.get("safe_counts"),
            }
            for record in records
        ]
        safe_summary = summarize_records_v2(
            safe_records, include_safe_normalization=False
        )
        action_counts: Counter[str] = Counter()
        normalized_samples = 0
        for record in records:
            actions = record.get("safe_normalization_actions") or {}
            if actions:
                normalized_samples += 1
                action_counts.update(actions)
        summary["safe_normalization"] = {
            "scope": "already_parseable_json_only",
            "repairs_invalid_json": any(
                record.get("json_suffix_repair_applied") for record in records
            ),
            "json_suffix_recovered_sample_count": sum(
                bool(record.get("json_suffix_repair_applied")) for record in records
            ),
            "normalization_applied_sample_count": normalized_samples,
            "action_counts": dict(sorted(action_counts.items())),
            "schema_valid_rate": safe_summary["schema_valid_rate"],
            "complete_success_rate": safe_summary["complete_success_rate"],
            "conditional_metrics": safe_summary["conditional_metrics"],
            "coverage_adjusted_metrics": safe_summary["coverage_adjusted_metrics"],
        }
    return summary
