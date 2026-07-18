import uuid
from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


REQUEST_ID_HEADER = "X-Request-ID"


def ensure_request_id(request: Request) -> str:
    request_id = getattr(request.state, "request_id", None)
    if not request_id:
        request_id = f"REQ_{uuid.uuid4().hex[:20].upper()}"
        request.state.request_id = request_id
    return request_id


def api_response(
    request: Request,
    status_code: int,
    msg: str,
    data: Any,
    error: dict[str, Any] | None = None,
) -> JSONResponse:
    request_id = ensure_request_id(request)
    content = {
        "code": status_code,
        "msg": msg,
        "data": data,
        "request_id": request_id,
    }
    if error is not None:
        content["error"] = error
    return JSONResponse(
        status_code=status_code,
        content=content,
        headers={REQUEST_ID_HEADER: request_id},
    )


def error_response(
    request: Request,
    status_code: int,
    msg: str,
    error_type: str,
    retryable: bool = False,
    details: list[Any] | None = None,
    data: Any = None,
) -> JSONResponse:
    return api_response(
        request=request,
        status_code=status_code,
        msg=msg,
        data=data,
        error={
            "type": error_type,
            "retryable": retryable,
            "details": details or [],
        },
    )


def validation_error_response(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    details = [
        {
            "loc": [str(item) for item in error.get("loc", ())],
            "msg": str(error.get("msg", "")),
            "type": str(error.get("type", "validation_error")),
        }
        for error in exc.errors()
    ]
    return error_response(
        request=request,
        status_code=422,
        msg="请求参数不合法",
        error_type="VALIDATION_ERROR",
        details=details,
    )


HTTP_ERROR_TYPES = {
    400: ("请求错误", "BAD_REQUEST", False),
    404: ("任务不存在", "TASK_NOT_FOUND", False),
    409: ("任务状态冲突", "TASK_NOT_READY", False),
    413: ("文件过大", "FILE_TOO_LARGE", False),
    422: ("请求参数不合法", "VALIDATION_ERROR", False),
    503: ("模型服务不可用", "MODEL_SERVICE_UNAVAILABLE", True),
    504: ("模型服务超时", "MODEL_TIMEOUT", True),
}


def http_error_response(request: Request, status_code: int) -> JSONResponse:
    msg, error_type, retryable = HTTP_ERROR_TYPES.get(
        status_code,
        ("服务内部错误", "INTERNAL_ERROR", False),
    )
    return error_response(
        request=request,
        status_code=status_code,
        msg=msg,
        error_type=error_type,
        retryable=retryable,
    )
