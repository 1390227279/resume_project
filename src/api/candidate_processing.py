from typing import Any, Mapping, Sequence

from src.api.model_contract import QWEN_FALLBACK_SOURCE, S2ExtractionResult


MIN_NATIVE_PDF_TEXT_CHARS = 200


SAFE_MODEL_MESSAGES = {
    "MODEL_TIMEOUT": "模型服务请求超时",
    "MODEL_SERVICE_UNAVAILABLE": "模型服务不可用",
    "OCR_SERVICE_UNAVAILABLE": "OCR 服务不可用",
    "MODEL_INVALID_RESPONSE": "模型服务响应不合法",
}


def pdf_strip_fallback(
    page_dict: dict[str, Any],
    y0_pdf: float,
    y1_pdf: float,
) -> S2ExtractionResult:
    fallback_lines = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        block_top = block.get("bbox", (0, 0, 0, 0))[1]
        block_bottom = block.get("bbox", (0, 0, 0, 0))[3]
        if block_bottom < y0_pdf or block_top > y1_pdf:
            continue
        for line in block.get("lines", []):
            line_text = " ".join(
                span.get("text", "")
                for span in line.get("spans", [])
            ).strip()
            if line_text:
                fallback_lines.append(line_text)
    return S2ExtractionResult(
        parse_source=QWEN_FALLBACK_SOURCE,
        raw_text="\n".join(fallback_lines),
    )


def prefer_native_pdf_text(
    extraction: S2ExtractionResult,
    native_pdf_text: str,
    min_chars: int = MIN_NATIVE_PDF_TEXT_CHARS,
) -> S2ExtractionResult:
    """数字 PDF 在 OCR 未得到合法 JSON 时优先使用可靠的文本层。"""
    native_text = native_pdf_text.strip()
    if extraction.parsed_resume is not None or len(native_text) < min_chars:
        return extraction
    return S2ExtractionResult(
        parse_source=QWEN_FALLBACK_SOURCE,
        raw_text=native_text,
    )


def scaled_progress(
    start: int,
    span: int,
    completed: int,
    total: int,
) -> int:
    if total <= 0:
        return start
    bounded_completed = min(max(completed, 0), total)
    return start + int((bounded_completed / total) * span)


def build_candidate_failure(
    resume_id: str,
    source_filename: str,
    stage: str,
    exception: Exception,
) -> dict[str, Any]:
    error_type = getattr(exception, "error_type", None)
    retryable = bool(getattr(exception, "retryable", False))
    if error_type not in SAFE_MODEL_MESSAGES:
        error_type = "CANDIDATE_PROCESSING_FAILED"
        retryable = False

    default_message = "候选人解析失败" if stage == "ocr" else "候选人评估失败"
    return {
        "resume_id": resume_id,
        "source_filename": source_filename,
        "stage": stage,
        "error": {
            "type": error_type,
            "message": SAFE_MODEL_MESSAGES.get(error_type, default_message),
            "retryable": retryable,
        },
    }


def candidate_summary(
    recalled_count: int,
    succeeded_count: int,
    failures: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    return {
        "recalled_count": recalled_count,
        "succeeded_count": succeeded_count,
        "failed_count": len(failures),
    }


def aggregate_candidate_error(
    failures: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    retryable_errors = [
        failure.get("error", {})
        for failure in failures
        if failure.get("error", {}).get("retryable")
    ]
    if retryable_errors:
        return {
            "type": retryable_errors[0].get("type", "MODEL_SERVICE_UNAVAILABLE"),
            "message": "所有候选人处理失败",
            "retryable": True,
        }
    return {
        "type": "INTERNAL_ERROR",
        "message": "所有候选人处理失败",
        "retryable": False,
    }
