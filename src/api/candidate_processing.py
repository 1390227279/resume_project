from typing import Any, Mapping, Sequence

from src.api.model_contract import QWEN_FALLBACK_SOURCE, S2ExtractionResult


MIN_NATIVE_PDF_TEXT_CHARS = 200
MIN_USABLE_OCR_TEXT_CHARS = 20
MAX_OCR_TO_NATIVE_LENGTH_RATIO = 3
MAX_PLAUSIBLE_OCR_TEXT_CHARS = 12000


SAFE_MODEL_MESSAGES = {
    "MODEL_INPUT_TOO_LONG": "岗位或简历超过评分输入长度，请精简后重新提交",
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
    """OCR 失败、过短或异常膨胀时才使用可靠的 PDF 文字层兜底。"""
    native_text = native_pdf_text.strip()
    if extraction.parsed_resume is not None or len(native_text) < min_chars:
        return extraction
    ocr_text = extraction.raw_text.strip()
    ocr_is_unusable = len(ocr_text) < MIN_USABLE_OCR_TEXT_CHARS
    ocr_is_abnormally_long = len(ocr_text) > max(
        MAX_PLAUSIBLE_OCR_TEXT_CHARS,
        len(native_text) * MAX_OCR_TO_NATIVE_LENGTH_RATIO,
    )
    if not ocr_is_unusable and not ocr_is_abnormally_long:
        return extraction
    return S2ExtractionResult(
        parse_source=QWEN_FALLBACK_SOURCE,
        raw_text=native_text,
    )


def ocr_page_regions(
    image_height: int,
    mode: str = "full",
) -> list[tuple[int, int]]:
    """返回 OCR 图像区域；full 用于整页实验，thirds 保留为对照组。"""
    if image_height <= 0:
        raise ValueError("页面图像高度必须大于 0")
    if mode == "full":
        return [(0, image_height)]
    if mode != "thirds":
        raise ValueError("不支持的 OCR 页面模式")

    overlap = int(image_height * 0.05)
    regions = [
        (0, int(image_height * 0.35) + overlap),
        (
            int(image_height * 0.35) - overlap,
            int(image_height * 0.70) + overlap,
        ),
        (int(image_height * 0.70) - overlap, image_height),
    ]
    return [
        (max(0, y0), min(image_height, y1))
        for y0, y1 in regions
    ]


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
        "scored_count": succeeded_count,
        "processed_count": succeeded_count + len(failures),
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
            "message": f"本次未获得有效评分，{len(failures)}份简历处理失败",
            "retryable": True,
        }
    return {
        "type": "INTERNAL_ERROR",
        "message": f"本次未获得有效评分，{len(failures)}份简历处理失败",
        "retryable": False,
    }
