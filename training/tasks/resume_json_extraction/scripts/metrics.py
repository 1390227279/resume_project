#!/usr/bin/env python3
"""Deterministic metrics shared by baseline and future adapter evaluation."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Iterable


TOP_FIELDS = {"basics", "work", "education", "skills"}
BASICS_FIELDS = {"name", "label", "email", "phone"}
WORK_FIELDS = {"name", "position", "startDate", "endDate", "summary"}
EDUCATION_FIELDS = {"institution", "area", "studyType", "startDate", "endDate"}
SKILL_FIELDS = {"name", "keywords"}
FIELD_DIAGNOSTIC_SECTIONS = {
    "work": (tuple(sorted(WORK_FIELDS)), ("name", "position")),
    "education": (tuple(sorted(EDUCATION_FIELDS)), ("institution", "area", "studyType")),
    "skills": (("name", "keywords"), ("name",)),
}
FIELD_ALIGNMENT_THRESHOLD = 0.6
SAFE_NORMALIZATION_VERSION = "parsed_resume_safe_shape_v1"


@dataclass(frozen=True)
class ParsedPrediction:
    value: dict[str, Any] | None
    json_parse_ok: bool
    schema_valid: bool
    error: str | None = None


@dataclass(frozen=True)
class SafeNormalization:
    value: dict[str, Any] | None
    actions: dict[str, int]


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Decode the first top-level object; never recover a nested child from a broken root."""
    decoder = json.JSONDecoder()
    index = text.find("{")
    if index < 0:
        return None
    try:
        value, _ = decoder.raw_decode(text[index:])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _exact_keys(value: Any, fields: set[str]) -> bool:
    return isinstance(value, dict) and set(value) == fields


def _string_object(value: Any, fields: set[str]) -> bool:
    return _exact_keys(value, fields) and all(
        isinstance(value[field], str) for field in fields
    )


def schema_valid(value: Any) -> bool:
    if not _exact_keys(value, TOP_FIELDS):
        return False
    if not _string_object(value["basics"], BASICS_FIELDS):
        return False
    for section, fields in (
        ("work", WORK_FIELDS),
        ("education", EDUCATION_FIELDS),
    ):
        items = value[section]
        if not isinstance(items, list) or not all(
            _string_object(item, fields) for item in items
        ):
            return False
    skills = value["skills"]
    if not isinstance(skills, list):
        return False
    for skill in skills:
        if not _exact_keys(skill, SKILL_FIELDS):
            return False
        if not isinstance(skill["name"], str):
            return False
        keywords = skill["keywords"]
        if not isinstance(keywords, list) or not all(
            isinstance(keyword, str) for keyword in keywords
        ):
            return False
    return True


def parse_prediction(text: str) -> ParsedPrediction:
    if not isinstance(text, str) or not text.strip():
        return ParsedPrediction(None, False, False, "EMPTY_OUTPUT")
    value = extract_first_json_object(text)
    if value is None:
        return ParsedPrediction(None, False, False, "JSON_NOT_FOUND")
    if not schema_valid(value):
        return ParsedPrediction(value, True, False, "SCHEMA_INVALID")
    return ParsedPrediction(value, True, True)


def _normalized_string_field(
    item: dict[str, Any], field: str, actions: Counter
) -> str:
    if field not in item:
        actions["fill_missing_scalar"] += 1
        return ""
    value = item[field]
    if isinstance(value, str):
        return value
    actions["replace_non_string_scalar"] += 1
    return ""


def _drop_extra_fields(
    item: dict[str, Any], allowed_fields: set[str], actions: Counter
) -> None:
    actions["drop_extra_field"] += len(set(item) - allowed_fields)


def _normalized_object_list(
    value: Any,
    fields: set[str],
    actions: Counter,
) -> list[dict[str, str]]:
    if not isinstance(value, list):
        actions["replace_non_list_section"] += 1
        return []
    normalized = []
    for item in value:
        if not isinstance(item, dict):
            actions["drop_non_object_item"] += 1
            continue
        _drop_extra_fields(item, fields, actions)
        normalized.append(
            {
                field: _normalized_string_field(item, field, actions)
                for field in sorted(fields)
            }
        )
    return normalized


def normalize_parsed_resume(value: Any) -> SafeNormalization:
    """Normalize only an already parsed object without inventing resume facts.

    This deliberately does not repair JSON syntax. It fills required missing
    values with the contract's empty values, drops unknown fields and invalid
    item types, and preserves valid strings verbatim.
    """
    if not isinstance(value, dict):
        return SafeNormalization(None, {})

    actions: Counter = Counter()
    _drop_extra_fields(value, TOP_FIELDS, actions)

    raw_basics = value.get("basics")
    if not isinstance(raw_basics, dict):
        actions["replace_non_object_basics"] += 1
        raw_basics = {}
    _drop_extra_fields(raw_basics, BASICS_FIELDS, actions)
    basics = {
        field: _normalized_string_field(raw_basics, field, actions)
        for field in sorted(BASICS_FIELDS)
    }

    work = _normalized_object_list(value.get("work"), WORK_FIELDS, actions)
    education = _normalized_object_list(
        value.get("education"), EDUCATION_FIELDS, actions
    )

    raw_skills = value.get("skills")
    skills = []
    if not isinstance(raw_skills, list):
        actions["replace_non_list_section"] += 1
    else:
        for item in raw_skills:
            if not isinstance(item, dict):
                actions["drop_non_object_item"] += 1
                continue
            _drop_extra_fields(item, SKILL_FIELDS, actions)
            raw_keywords = item.get("keywords")
            if not isinstance(raw_keywords, list):
                actions["replace_non_list_keywords"] += 1
                keywords = []
            else:
                keywords = [
                    keyword for keyword in raw_keywords if isinstance(keyword, str)
                ]
                actions["drop_non_string_keyword"] += len(raw_keywords) - len(keywords)
            skills.append(
                {
                    "keywords": keywords,
                    "name": _normalized_string_field(item, "name", actions),
                }
            )

    normalized = {
        "basics": basics,
        "work": work,
        "education": education,
        "skills": skills,
    }
    if not schema_valid(normalized):
        raise AssertionError("safe normalization produced an invalid schema")
    return SafeNormalization(
        normalized,
        dict(sorted((name, count) for name, count in actions.items() if count)),
    )


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _canonical_item(item: dict[str, Any], fields: Iterable[str]) -> tuple[Any, ...]:
    parts = []
    for field in fields:
        value = item[field]
        if isinstance(value, list):
            parts.append(tuple(sorted(normalize_text(part) for part in value)))
        else:
            parts.append(normalize_text(value))
    return tuple(parts)


def _multiset_counts(
    predicted: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    fields: Iterable[str],
) -> tuple[int, int, int]:
    predicted_counter = Counter(_canonical_item(item, fields) for item in predicted)
    gold_counter = Counter(_canonical_item(item, fields) for item in gold)
    true_positive = sum((predicted_counter & gold_counter).values())
    false_positive = sum((predicted_counter - gold_counter).values())
    false_negative = sum((gold_counter - predicted_counter).values())
    return true_positive, false_positive, false_negative


def _normalized_value(value: Any) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(sorted(normalize_text(str(part)) for part in value))
    return (normalize_text(str(value)),)


def _value_exact(left: Any, right: Any) -> bool:
    return _normalized_value(left) == _normalized_value(right)


def _text_similarity(left: Any, right: Any) -> float:
    left_text = " | ".join(part for part in _normalized_value(left) if part)
    right_text = " | ".join(part for part in _normalized_value(right) if part)
    if not left_text or not right_text:
        return 0.0
    if left_text == right_text:
        return 1.0
    return SequenceMatcher(None, left_text, right_text, autojunk=False).ratio()


def _align_items(
    predicted: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    anchor_fields: Iterable[str],
) -> list[tuple[int, int]]:
    """Greedily align list items using visible anchor text for diagnostics only."""
    candidates = []
    for predicted_index, predicted_item in enumerate(predicted):
        for gold_index, gold_item in enumerate(gold):
            score = max(
                (
                    _text_similarity(predicted_item.get(field, ""), gold_item.get(field, ""))
                    for field in anchor_fields
                ),
                default=0.0,
            )
            if score >= FIELD_ALIGNMENT_THRESHOLD:
                candidates.append((-score, predicted_index, gold_index))
    matches = []
    used_predicted = set()
    used_gold = set()
    for _, predicted_index, gold_index in sorted(candidates):
        if predicted_index in used_predicted or gold_index in used_gold:
            continue
        used_predicted.add(predicted_index)
        used_gold.add(gold_index)
        matches.append((predicted_index, gold_index))
    return sorted(matches, key=lambda pair: pair[1])


def _field_diagnostic_counts(
    predicted: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    fields: Iterable[str],
    anchor_fields: Iterable[str],
    prefix: str,
) -> dict[str, int]:
    fields = tuple(fields)
    matches = _align_items(predicted, gold, anchor_fields)
    counts = {
        f"{prefix}_diagnostic_matched_items": len(matches),
        f"{prefix}_diagnostic_gold_items": len(gold),
        f"{prefix}_diagnostic_predicted_items": len(predicted),
    }
    for field in fields:
        counts[f"{prefix}_field_{field}_correct"] = sum(
            _value_exact(predicted[predicted_index][field], gold[gold_index][field])
            for predicted_index, gold_index in matches
        )
        counts[f"{prefix}_field_{field}_total"] = len(gold)
    return counts


def safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def repetition_stats(text: str, ngram_size: int = 4) -> dict[str, Any]:
    """Measure obvious long-output degeneration without judging normal JSON keys."""
    tokens = re.findall(r"\w+|[^\w\s]", str(text or "").casefold())
    ngrams = [tuple(tokens[index : index + ngram_size]) for index in range(len(tokens) - ngram_size + 1)]
    if not ngrams:
        return {"ngram_size": ngram_size, "ngram_count": 0, "repeat_ratio": 0.0, "repetitive": False}
    repeat_ratio = 1.0 - (len(set(ngrams)) / len(ngrams))
    return {
        "ngram_size": ngram_size,
        "ngram_count": len(ngrams),
        "repeat_ratio": repeat_ratio,
        "repetitive": len(ngrams) >= 50 and repeat_ratio >= 0.7,
    }


def prf(true_positive: int, false_positive: int, false_negative: int) -> dict[str, float]:
    precision = safe_ratio(true_positive, true_positive + false_positive)
    recall = safe_ratio(true_positive, true_positive + false_negative)
    f1 = safe_ratio(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def sample_counts(predicted: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    basics_correct = sum(
        normalize_text(predicted["basics"][field])
        == normalize_text(gold["basics"][field])
        for field in sorted(BASICS_FIELDS)
    )
    work = _multiset_counts(predicted["work"], gold["work"], sorted(WORK_FIELDS))
    education = _multiset_counts(
        predicted["education"], gold["education"], sorted(EDUCATION_FIELDS)
    )
    skills = _multiset_counts(predicted["skills"], gold["skills"], ("name", "keywords"))
    exact_match = all(
        (
            basics_correct == len(BASICS_FIELDS),
            work[1] == 0 and work[2] == 0,
            education[1] == 0 and education[2] == 0,
            skills[1] == 0 and skills[2] == 0,
        )
    )
    false_positive = work[1] + education[1] + skills[1]
    predicted_items = (
        len(predicted["work"])
        + len(predicted["education"])
        + len(predicted["skills"])
    )
    counts = {
        "basics_correct": basics_correct,
        "basics_total": len(BASICS_FIELDS),
        "work_tp": work[0],
        "work_fp": work[1],
        "work_fn": work[2],
        "education_tp": education[0],
        "education_fp": education[1],
        "education_fn": education[2],
        "skills_tp": skills[0],
        "skills_fp": skills[1],
        "skills_fn": skills[2],
        "hallucinated_items": false_positive,
        "predicted_items": predicted_items,
        "exact_match": exact_match,
    }
    for field in sorted(BASICS_FIELDS):
        counts[f"basics_field_{field}_correct"] = int(
            normalize_text(predicted["basics"][field])
            == normalize_text(gold["basics"][field])
        )
        counts[f"basics_field_{field}_total"] = 1
    for section, (fields, anchor_fields) in FIELD_DIAGNOSTIC_SECTIONS.items():
        counts.update(
            _field_diagnostic_counts(
                predicted[section],
                gold[section],
                fields,
                anchor_fields,
                section,
            )
        )
    return counts


def _field_diagnostic_summary(aggregate: Counter) -> dict[str, Any]:
    sections: dict[str, Any] = {}
    for section, (fields, _) in FIELD_DIAGNOSTIC_SECTIONS.items():
        gold_items = aggregate[f"{section}_diagnostic_gold_items"]
        matched_items = aggregate[f"{section}_diagnostic_matched_items"]
        sections[section] = {
            "matched_items": matched_items,
            "gold_items": gold_items,
            "predicted_items": aggregate[f"{section}_diagnostic_predicted_items"],
            "matched_item_rate": safe_ratio(matched_items, gold_items),
            "field_accuracy": {
                field: safe_ratio(
                    aggregate[f"{section}_field_{field}_correct"],
                    aggregate[f"{section}_field_{field}_total"],
                )
                for field in fields
            },
        }
    return {
        "method": "greedy_anchor_alignment_v1",
        "alignment_threshold": FIELD_ALIGNMENT_THRESHOLD,
        "basics_field_accuracy": {
            field: safe_ratio(
                aggregate[f"basics_field_{field}_correct"],
                aggregate[f"basics_field_{field}_total"],
            )
            for field in sorted(BASICS_FIELDS)
        },
        **sections,
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    parse_count = sum(bool(record.get("json_parse_ok")) for record in records)
    valid_count = sum(bool(record.get("schema_valid")) for record in records)
    empty_count = sum(not str(record.get("raw_output") or "").strip() for record in records)
    truncated_count = sum(bool(record.get("truncated")) for record in records)
    repetitive_count = sum(bool(record.get("repetitive_output")) for record in records)
    aggregate = Counter()
    latencies = []
    failures = Counter()
    exact_count = 0
    for record in records:
        if record.get("latency_seconds") is not None:
            latencies.append(float(record["latency_seconds"]))
        if record.get("error"):
            failures[str(record["error"])] += 1
        counts = record.get("counts")
        if isinstance(counts, dict):
            aggregate.update(counts)
            exact_count += int(bool(counts.get("exact_match")))

    work_metrics = prf(
        aggregate["work_tp"], aggregate["work_fp"], aggregate["work_fn"]
    )
    education_metrics = prf(
        aggregate["education_tp"],
        aggregate["education_fp"],
        aggregate["education_fn"],
    )
    skill_metrics = prf(
        aggregate["skills_tp"], aggregate["skills_fp"], aggregate["skills_fn"]
    )
    return {
        "sample_count": total,
        "json_parse_rate": safe_ratio(parse_count, total),
        "schema_valid_rate": safe_ratio(valid_count, total),
        "basics_field_accuracy": safe_ratio(
            aggregate["basics_correct"], aggregate["basics_total"]
        ),
        "work": work_metrics,
        "education": education_metrics,
        "skills": skill_metrics,
        "field_diagnostics": _field_diagnostic_summary(aggregate),
        "hallucination_rate": (
            safe_ratio(
                aggregate["hallucinated_items"],
                aggregate["predicted_items"],
            )
            if valid_count > 0 and aggregate["predicted_items"] > 0
            else None
        ),
        "structured_samples_evaluated": valid_count,
        "complete_success_rate": safe_ratio(exact_count, total),
        "empty_output_rate": safe_ratio(empty_count, total),
        "truncation_rate": safe_ratio(truncated_count, total),
        "repetitive_output_rate": safe_ratio(repetitive_count, total),
        "latency_seconds_mean": safe_ratio(sum(latencies), len(latencies)),
        "latency_seconds_max": max(latencies, default=0.0),
        "peak_gpu_memory_mb": max(
            (float(record.get("peak_gpu_memory_mb") or 0.0) for record in records),
            default=0.0,
        ),
        "failure_counts": dict(sorted(failures.items())),
    }
