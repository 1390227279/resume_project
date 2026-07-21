import json
from dataclasses import dataclass
from typing import Any, Iterable

from pydantic import ValidationError

from src.api.schemas import AIEvaluationSchema, ParsedResumeSchema


DIRECT_JSON_SOURCE = "deepseek_direct_json"
QWEN_FALLBACK_SOURCE = "qwen_fallback"
PARSED_RESUME_FIELDS = {"basics", "education", "work", "skills"}
AI_EVALUATION_FIELDS = {
    "overall_score",
    "radar_dimensions",
    "pros",
    "cons",
    "advice",
}
RADAR_DIMENSION_FIELDS = {
    "technical",
    "experience",
    "education",
    "communication",
    "leadership",
    "stability",
}
MAX_FALLBACK_TEXT_CHARS = 24000
TRUNCATION_MARKER = "\n\n[中间过长内容已截断]\n\n"


@dataclass(frozen=True)
class S2ExtractionResult:
    parse_source: str
    raw_text: str = ""
    parsed_resume: dict[str, Any] | None = None


def _json_objects(text: str) -> Iterable[dict[str, Any]]:
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            yield value


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    return next(iter(_json_objects(text)), None)


def _direct_resume_candidate(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str):
        for candidate in _json_objects(value):
            parsed = _direct_resume_candidate(candidate)
            if parsed is not None:
                return parsed
        return None

    if not isinstance(value, dict):
        return None

    candidate = value.get("parsed_resume", value)
    if not isinstance(candidate, dict):
        return None
    if not PARSED_RESUME_FIELDS.issubset(candidate):
        return None

    try:
        return ParsedResumeSchema.model_validate(candidate).model_dump()
    except ValidationError:
        return None


def normalize_s2_output(data: Any) -> S2ExtractionResult:
    """将新旧 S2 响应统一成直接 JSON 或 Qwen 回退两种内部结果。"""
    direct_resume = _direct_resume_candidate(data)
    if direct_resume is not None:
        return S2ExtractionResult(
            parse_source=DIRECT_JSON_SOURCE,
            parsed_resume=direct_resume,
        )

    if isinstance(data, dict):
        raw_value = data.get("raw_text", data.get("text"))
        if isinstance(raw_value, str):
            raw_text = raw_value
        else:
            raw_text = json.dumps(data, ensure_ascii=False)
    elif data is None:
        raw_text = ""
    else:
        raw_text = str(data)

    return S2ExtractionResult(
        parse_source=QWEN_FALLBACK_SOURCE,
        raw_text=raw_text,
    )


def validate_parsed_resume_output(value: Any) -> dict[str, Any]:
    parsed_resume = _direct_resume_candidate(value)
    if parsed_resume is None:
        raise ValueError("模型输出缺少完整 ParsedResume")
    return parsed_resume


def validate_ai_evaluation_output(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or not AI_EVALUATION_FIELDS.issubset(value):
        raise ValueError("模型输出缺少完整 AIEvaluation")
    radar = value.get("radar_dimensions")
    if not isinstance(radar, dict) or not RADAR_DIMENSION_FIELDS.issubset(radar):
        raise ValueError("模型输出缺少完整雷达维度")
    return AIEvaluationSchema.model_validate(value).model_dump()


def normalize_qwen_fallback_output(value: Any) -> dict[str, Any]:
    """兼容旧版 Qwen 已生成的 JSON，同时保持网关输出契约稳定。"""
    if not isinstance(value, dict):
        raise ValueError("Qwen 输出不是 JSON 对象")

    raw_resume = value.get("parsed_resume")
    raw_evaluation = value.get("ai_evaluation")
    if not isinstance(raw_resume, dict) or not isinstance(raw_evaluation, dict):
        raise ValueError("Qwen 输出缺少 parsed_resume 或 ai_evaluation")
    if not PARSED_RESUME_FIELDS.intersection(raw_resume):
        raise ValueError("Qwen 输出不包含可识别的简历字段")
    if not AI_EVALUATION_FIELDS.intersection(raw_evaluation):
        raise ValueError("Qwen 输出不包含可识别的评价字段")

    normalized_resume = dict(raw_resume)
    normalized_work = []
    raw_work = normalized_resume.get("work")
    if isinstance(raw_work, list):
        for item in raw_work:
            if not isinstance(item, dict):
                continue
            normalized_item = dict(item)
            if not normalized_item.get("name") and normalized_item.get("company"):
                normalized_item["name"] = normalized_item["company"]
            normalized_work.append(normalized_item)
    normalized_resume["work"] = normalized_work

    normalized_evaluation = dict(raw_evaluation)
    for field in ("pros", "cons"):
        field_value = normalized_evaluation.get(field)
        if isinstance(field_value, str):
            normalized_evaluation[field] = [field_value] if field_value.strip() else []
    if normalized_evaluation.get("advice") is None:
        normalized_evaluation["advice"] = ""

    try:
        parsed_resume = ParsedResumeSchema.model_validate(normalized_resume).model_dump()
        ai_evaluation = AIEvaluationSchema.model_validate(
            normalized_evaluation
        ).model_dump()
    except ValidationError as exc:
        raise ValueError("Qwen 输出字段类型不兼容") from exc

    return {
        "parsed_resume": parsed_resume,
        "ai_evaluation": ai_evaluation,
    }


def bound_fallback_text(
    text: str,
    max_chars: int = MAX_FALLBACK_TEXT_CHARS,
) -> str:
    clean_text = text.strip()
    if max_chars <= 0 or len(clean_text) <= max_chars:
        return clean_text

    content_budget = max_chars - len(TRUNCATION_MARKER)
    if content_budget <= 1:
        return clean_text[:max_chars]
    head_length = max(1, content_budget * 3 // 4)
    tail_length = content_budget - head_length
    return (
        clean_text[:head_length]
        + TRUNCATION_MARKER
        + clean_text[-tail_length:]
    )


def merge_parsed_resumes(resumes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """稳定合并多页或多条带的合法 ParsedResume 片段。"""
    merged = ParsedResumeSchema().model_dump()
    seen_items = {"education": set(), "work": set(), "skills": set()}

    for raw_resume in resumes:
        resume = ParsedResumeSchema.model_validate(raw_resume).model_dump()
        for field, value in resume["basics"].items():
            if value and not merged["basics"][field]:
                merged["basics"][field] = value

        for field in ("education", "work", "skills"):
            for item in resume[field]:
                identity = json.dumps(item, ensure_ascii=False, sort_keys=True)
                if identity not in seen_items[field]:
                    seen_items[field].add(identity)
                    merged[field].append(item)

    return ParsedResumeSchema.model_validate(merged).model_dump()


def combine_s2_results(
    results: Iterable[S2ExtractionResult],
) -> S2ExtractionResult:
    """所有片段均合法时直出 JSON，否则保留内容并统一进入 Qwen 回退。"""
    parts = list(results)
    direct_parts = [part.parsed_resume for part in parts if part.parsed_resume is not None]
    if parts and len(direct_parts) == len(parts):
        return S2ExtractionResult(
            parse_source=DIRECT_JSON_SOURCE,
            parsed_resume=merge_parsed_resumes(direct_parts),
        )

    fallback_parts = []
    for part in parts:
        if part.raw_text.strip():
            fallback_parts.append(part.raw_text.strip())
        elif part.parsed_resume is not None:
            fallback_parts.append(json.dumps(part.parsed_resume, ensure_ascii=False))

    return S2ExtractionResult(
        parse_source=QWEN_FALLBACK_SOURCE,
        raw_text=bound_fallback_text("\n\n".join(fallback_parts)),
    )
