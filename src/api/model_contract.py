import json
import re
from dataclasses import dataclass
from typing import Any, Iterable

from pydantic import ValidationError

from src.api.schemas import AIEvaluationSchema, ParsedResumeSchema


DIRECT_JSON_SOURCE = "deepseek_direct_json"
QWEN_FALLBACK_SOURCE = "qwen_fallback"
PARSED_RESUME_FIELDS = {"basics", "education", "work", "projects", "skills"}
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
    extraction_source: str = ""


def _has_nonblank_text(item: Any) -> bool:
    if isinstance(item, str):
        return bool(item.strip())
    if isinstance(item, dict):
        return any(_has_nonblank_text(part) for part in item.values())
    if isinstance(item, list):
        return any(_has_nonblank_text(part) for part in item)
    return False


def has_resume_facts(value: Any) -> bool:
    """Structural validity alone does not prove any visible fact was extracted."""
    return isinstance(value, dict) and any(_has_nonblank_text(value.get(field)) for field in PARSED_RESUME_FIELDS)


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


def _repair_incomplete_json_object(text: str) -> dict[str, Any] | None:
    """Close only an unfinished JSON string/container suffix.

    This is deliberately conservative: it never edits the generated prefix,
    changes keys, or invents content. It only appends the closing quote/brackets
    needed when generation stopped at the end of a JSON object.
    """
    start = text.find("{")
    if start < 0:
        return None
    candidate = text[start:]
    stack: list[str] = []
    in_string = False
    escaped = False
    for character in candidate:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "{[":
            stack.append(character)
        elif character in "}]":
            expected = "{" if character == "}" else "["
            if not stack or stack[-1] != expected:
                return None
            stack.pop()
    if not stack and not in_string:
        return None
    suffix = ('\\"' if escaped else '"') if in_string else ""
    suffix += "".join("}" if opener == "{" else "]" for opener in reversed(stack))
    try:
        value, _ = json.JSONDecoder().raw_decode(candidate + suffix)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    return next(iter(_json_objects(text)), None)


def _direct_resume_candidate(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str):
        for candidate in _json_objects(value):
            parsed = _direct_resume_candidate(candidate)
            if parsed is not None:
                return parsed
        repaired = _repair_incomplete_json_object(value)
        if repaired is not None:
            parsed = _direct_resume_candidate(repaired)
            if parsed is not None:
                return parsed
        return None

    if not isinstance(value, dict):
        return None

    candidate = value.get("parsed_resume", value)
    if not isinstance(candidate, dict):
        return None
    # Legacy four-section payloads may safely receive an empty projects array.
    if not (PARSED_RESUME_FIELDS - {"projects"}).issubset(candidate):
        return None

    try:
        return ParsedResumeSchema.model_validate(candidate).model_dump()
    except ValidationError:
        return None


def normalize_s2_output(data: Any, *, require_facts: bool = False) -> S2ExtractionResult:
    """将新旧 S2 响应统一成直接 JSON 或 Qwen 回退两种内部结果。"""
    direct_resume = _direct_resume_candidate(data)
    if direct_resume is not None and (not require_facts or has_resume_facts(direct_resume)):
        return S2ExtractionResult(
            parse_source=DIRECT_JSON_SOURCE,
            parsed_resume=direct_resume,
            extraction_source=str(data.get("extraction_source", "v3")) if isinstance(data, dict) else "v3",
        )

    if isinstance(data, dict):
        raw_value = data.get("raw_text", data.get("text"))
        if isinstance(raw_value, str):
            raw_text = raw_value
        elif require_facts:
            raw_text = ""
        else:
            raw_text = json.dumps(data, ensure_ascii=False)
    elif direct_resume is not None and require_facts:
        raw_text = ""
    elif data is None:
        raw_text = ""
    else:
        raw_text = str(data)

    if require_facts and not isinstance(data, (dict, str)):
        raw_text = ""
    if require_facts and isinstance(data, str):
        try:
            decoded = json.loads(data)
        except (ValueError, TypeError):
            decoded = None
        if isinstance(decoded, (dict, list)) and not _has_nonblank_text(decoded):
            raw_text = ""

    return S2ExtractionResult(
        parse_source=QWEN_FALLBACK_SOURCE,
        raw_text=raw_text,
        extraction_source=str(data.get("extraction_source", "raw_text")) if isinstance(data, dict) else "raw_text",
    )


def validate_parsed_resume_output(value: Any) -> dict[str, Any]:
    parsed_resume = _direct_resume_candidate(value)
    if parsed_resume is None or not has_resume_facts(parsed_resume):
        raise ValueError("模型输出缺少完整 ParsedResume")
    return parsed_resume


def validate_ai_evaluation_output(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or not AI_EVALUATION_FIELDS.issubset(value):
        raise ValueError("模型输出缺少完整 AIEvaluation")
    radar = value.get("radar_dimensions")
    if not isinstance(radar, dict) or not RADAR_DIMENSION_FIELDS.issubset(radar):
        raise ValueError("模型输出缺少完整雷达维度")
    for score in [value["overall_score"], *radar.values()]:
        if type(score) is not int or not 0 <= score <= 100:
            raise ValueError("评分必须是0至100的整数")
    for key in ("pros", "cons"):
        items = value[key]
        if not isinstance(items, list) or len(items) > 3 or any(not isinstance(x, str) for x in items):
            raise ValueError("优势与缺口必须为最多3条文本")
    if not isinstance(value["advice"], str):
        raise ValueError("建议必须为文本")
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

    normalized_resume = _normalize_qwen_resume(raw_resume)
    # Legacy migration helper only. Production service uses strict validation directly.
    normalized_evaluation = _normalize_qwen_evaluation(raw_evaluation)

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


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "；".join(part for part in (_as_text(item) for item in value) if part)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _as_dict_list(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _as_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    return [text for text in (_as_text(item) for item in values) if text]


def _as_score(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        if match is None:
            return 0
        number = float(match.group())
    else:
        return 0
    return max(0, min(100, round(number)))


def _normalize_qwen_resume(value: dict[str, Any]) -> dict[str, Any]:
    basics_value = value.get("basics")
    basics = basics_value if isinstance(basics_value, dict) else {}
    normalized_basics = {
        "name": _as_text(basics.get("name")),
        "label": _as_text(basics.get("label", basics.get("title"))),
        "email": _as_text(basics.get("email")),
        "phone": _as_text(basics.get("phone")),
    }

    education = []
    for item in _as_dict_list(value.get("education")):
        education.append(
            {
                "institution": _as_text(item.get("institution", item.get("school"))),
                "area": _as_text(item.get("area", item.get("major"))),
                "studyType": _as_text(item.get("studyType", item.get("degree"))),
                "startDate": _as_text(item.get("startDate")),
                "endDate": _as_text(item.get("endDate")),
            }
        )

    work = []
    for item in _as_dict_list(value.get("work")):
        work.append(
            {
                "name": _as_text(
                    item.get("name", item.get("company", item.get("company_name")))
                ),
                "position": _as_text(item.get("position", item.get("title"))),
                "startDate": _as_text(item.get("startDate")),
                "endDate": _as_text(item.get("endDate")),
                "summary": _as_text(item.get("summary")),
            }
        )

    skills = []
    raw_skills = value.get("skills")
    skill_values = raw_skills if isinstance(raw_skills, list) else [raw_skills]
    for item in skill_values:
        if isinstance(item, dict):
            skills.append(
                {
                    "name": _as_text(item.get("name")),
                    "keywords": _as_text_list(item.get("keywords")),
                }
            )
        else:
            skill_name = _as_text(item)
            if skill_name:
                skills.append({"name": skill_name, "keywords": []})

    return {
        "basics": normalized_basics,
        "education": education,
        "work": work,
        "skills": skills,
        "projects": value.get("projects", []),
    }


def _normalize_qwen_evaluation(value: dict[str, Any]) -> dict[str, Any]:
    radar_value = value.get("radar_dimensions")
    radar = radar_value if isinstance(radar_value, dict) else {}
    return {
        "overall_score": _as_score(value.get("overall_score", value.get("score"))),
        "radar_dimensions": {
            field: _as_score(radar.get(field))
            for field in RADAR_DIMENSION_FIELDS
        },
        "pros": _as_text_list(value.get("pros")),
        "cons": _as_text_list(value.get("cons")),
        "advice": _as_text(value.get("advice")),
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
    seen_items = {field: set() for field in ("education", "work", "projects", "skills")}

    for raw_resume in resumes:
        resume = ParsedResumeSchema.model_validate(raw_resume).model_dump()
        for field, value in resume["basics"].items():
            if value and not merged["basics"][field]:
                merged["basics"][field] = value

        for field in ("education", "work", "projects", "skills"):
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
