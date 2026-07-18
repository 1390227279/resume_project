from typing import Any, Mapping, Sequence


SAFE_MODEL_MESSAGES = {
    "MODEL_TIMEOUT": "模型服务请求超时",
    "MODEL_SERVICE_UNAVAILABLE": "模型服务不可用",
    "OCR_SERVICE_UNAVAILABLE": "OCR 服务不可用",
    "MODEL_INVALID_RESPONSE": "模型服务响应不合法",
}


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
