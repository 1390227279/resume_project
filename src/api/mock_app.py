import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api.api_contract import (
    api_response,
    error_response,
    http_error_response,
    validation_error_response,
)
from src.api.schemas import TaskSubmitRequest
from src.api.task_events import (
    build_heartbeat_event,
    build_progress_event,
    build_terminal_event,
    next_event_id,
)
from src.api.upload_security import (
    UploadValidationError,
    safe_display_filename,
    validate_upload_metadata,
)


app = FastAPI(
    title="Nexus Core API Mock",
    version="1.0.0",
    description="不加载模型和真实简历的前后端契约 Mock。",
)

MOCK_TASKS: dict[str, dict[str, Any]] = {}
MOCK_BATCHES: dict[str, dict[str, Any]] = {}
MOCK_SESSIONS: set[str] = set()
MOCK_RESUMES: dict[str, dict[str, Any]] = {
    "RESUME_MOCK_001.pdf": {
        "resume_id": "RESUME_MOCK_001.pdf",
        "source_filename": "mock-candidate.pdf",
        "size_bytes": 1024,
        "recall_mode": "faiss",
    }
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _candidate() -> dict[str, Any]:
    return {
        "resume_id": "RESUME_MOCK_001",
        "source_filename": "mock-candidate.pdf",
        "parse_source": "deepseek_direct_json",
        "parsed_resume": {
            "basics": {
                "name": "示例候选人",
                "label": "后端工程师",
                "email": "",
                "phone": "",
            },
            "education": [],
            "work": [],
            "skills": [{"name": "Python", "keywords": ["FastAPI"]}],
            "projects": [{"name":"Example API", "description":"Built a Python API with FastAPI.", "startDate":"2025", "endDate":"2026", "keywords":["Python"]}],
        },
        "ai_evaluation": {
            "overall_score": 82,
            "radar_dimensions": {
                "technical": 85,
                "experience": 80,
                "education": 75,
                "communication": 82,
                "leadership": 78,
                "stability": 88,
            },
            "pros": ["Relevant Python and FastAPI experience."],
            "cons": [],
            "advice": "Provide more evidence of production deployment experience.",
        },
    }


def _new_task(jd_text: str, target_count: int, retry_of: str | None = None):
    task_id = f"TASK_MOCK_{uuid.uuid4().hex[:8].upper()}"
    task = {
        "status": "queued",
        "stage": 0,
        "progress": 0,
        "msg": "初始化",
        "is_done": False,
        "event_sequence": 0,
        "created_at": _now(),
        "retry_of": retry_of,
        "request": {"jd_text": jd_text, "target_count": target_count},
        "results": [],
        "error": None,
    }
    MOCK_TASKS[task_id] = task
    return task_id, task


def seed_failed_task() -> str:
    task_id = "TASK_MOCK_FAILED"
    MOCK_TASKS[task_id] = {
        "status": "failed",
        "stage": 2,
        "progress": 70,
        "msg": "OCR 服务不可用",
        "is_done": True,
        "event_sequence": 0,
        "created_at": _now(),
        "retry_of": None,
        "request": {"jd_text": "Python 后端工程师", "target_count": 1},
        "results": [],
        "error": {
            "type": "OCR_SERVICE_UNAVAILABLE",
            "message": "OCR 服务不可用",
            "retryable": True,
        },
    }
    return task_id


seed_failed_task()


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    return validation_error_response(request, exc)


@app.exception_handler(StarletteHTTPException)
async def handle_http_error(request: Request, exc: StarletteHTTPException):
    return http_error_response(request, exc.status_code)


@app.get("/api/v1/system/health")
async def get_system_health(request: Request):
    return api_response(
        request,
        200,
        "服务正常",
        {
            "status": "ok",
            "services": {
                "gateway": "up",
                "recall": "up",
                "ocr": "up",
                "decision": "up",
            },
        },
    )


@app.get("/api/v1/system/capabilities")
async def get_system_capabilities(request: Request):
    return api_response(
        request,
        200,
        "操作成功",
        {
            "accepted_file_types": ["application/pdf"],
            "max_file_size_mb": 10,
            "max_files_per_batch": 20,
            "target_count_min": 1,
            "target_count_max": 25,
            "task_timeout_seconds": 14400,
            "max_concurrent_tasks": 1,
            "max_queued_tasks": 10,
            "session_ttl_seconds": 1800,
        },
    )


@app.post("/api/v1/session")
async def create_browser_session(request: Request):
    session_id = f"SESSION_{uuid.uuid4().hex.upper()}"
    MOCK_SESSIONS.add(session_id)
    return api_response(
        request,
        201,
        "临时会话已创建",
        {
            "session_id": session_id,
            "expires_in_seconds": 1800,
        },
    )


@app.post("/api/v1/session/{session_id}/heartbeat")
async def heartbeat_browser_session(session_id: str, request: Request):
    if session_id not in MOCK_SESSIONS:
        return error_response(
            request,
            404,
            "临时会话不存在或已过期",
            "SESSION_NOT_FOUND",
        )
    return api_response(
        request,
        200,
        "会话已续期",
        {
            "session_id": session_id,
            "expires_in_seconds": 1800,
        },
    )


@app.post("/api/v1/session/{session_id}/release")
async def release_browser_session(session_id: str, request: Request):
    if session_id not in MOCK_SESSIONS:
        return error_response(
            request,
            404,
            "临时会话不存在或已过期",
            "SESSION_NOT_FOUND",
        )
    return api_response(
        request,
        202,
        "会话清理已登记",
        {
            "session_id": session_id,
            "cleanup_after_seconds": 15,
        },
    )


@app.post("/api/v1/database/upload")
async def upload_database(
    request: Request,
    files: list[UploadFile] = File(...),
):
    accepted = []
    rejected = []
    for upload in files[:20]:
        try:
            filename = validate_upload_metadata(upload.filename, upload.content_type)
            accepted.append(filename)
        except UploadValidationError as error:
            rejected.append(
                {
                    "filename": safe_display_filename(upload.filename),
                    "reason": error.reason,
                }
            )

    if not accepted:
        return error_response(
            request,
            422,
            "所有文件均被拒绝",
            "VALIDATION_ERROR",
            details=rejected,
        )

    batch_id = f"BATCH_MOCK_{uuid.uuid4().hex[:8].upper()}"
    MOCK_BATCHES[batch_id] = {
        "batch_id": batch_id,
        "status": "succeeded",
        "total": len(accepted),
        "processed": len(accepted),
        "succeeded": len(accepted),
        "failed": 0,
        "errors": [],
    }
    return api_response(
        request,
        202,
        "文件已接收，正在入库",
        {
            "batch_id": batch_id,
            "accepted_count": len(accepted),
            "rejected": rejected,
        },
    )


@app.get("/api/v1/database/batch/{batch_id}")
async def get_batch_status(batch_id: str, request: Request):
    batch = MOCK_BATCHES.get(batch_id)
    if batch is None:
        return error_response(
            request,
            404,
            "入库批次不存在",
            "BATCH_NOT_FOUND",
        )
    return api_response(request, 200, "操作成功", batch)


@app.get("/api/v1/database/resumes")
async def list_database_resumes(request: Request):
    return api_response(
        request,
        200,
        "操作成功",
        {
            "total": len(MOCK_RESUMES),
            "resumes": list(MOCK_RESUMES.values()),
        },
    )


@app.delete("/api/v1/database/resume/{resume_id}")
async def delete_database_resume(resume_id: str, request: Request):
    resume = MOCK_RESUMES.pop(resume_id, None)
    if resume is None:
        return error_response(
            request,
            404,
            "简历不存在",
            "RESUME_NOT_FOUND",
        )
    return api_response(
        request,
        200,
        "简历已删除",
        {
            "resume_id": resume_id,
            "source_filename": resume["source_filename"],
            "removed_vectors": 1,
        },
    )


@app.post("/api/v1/task/submit")
async def submit_task(
    body: TaskSubmitRequest,
    background_tasks: BackgroundTasks,
    request: Request,
):
    task_id, task = _new_task(body.jd_text, body.target_count)
    return api_response(
        request,
        202,
        "任务已创建",
        {
            "task_id": task_id,
            "status": task["status"],
            "created_at": task["created_at"],
        },
    )


@app.get("/api/v1/task/stream/{task_id}")
async def stream_task_progress(task_id: str, request: Request):
    task = MOCK_TASKS.get(task_id)
    if task is None:
        return error_response(request, 404, "任务不存在", "TASK_NOT_FOUND")

    async def events():
        stages = [
            ("running", 1, 25, "召回完成"),
            ("running", 2, 70, "简历解析完成"),
            ("running", 3, 99, "候选人评估完成"),
        ]
        for status, stage, progress, message in stages:
            task.update(
                status=status,
                stage=stage,
                progress=progress,
                msg=message,
            )
            yield build_progress_event(
                task_id,
                task,
                event_id=next_event_id(task),
            )
            await asyncio.sleep(0.05)

        yield build_heartbeat_event(
            task_id,
            _now(),
            event_id=next_event_id(task),
        )
        task.update(
            status="succeeded",
            stage=4,
            progress=100,
            msg="评估完成",
            is_done=True,
            results=[_candidate()],
            candidate_summary={
                "recalled_count": 1,
                "succeeded_count": 1,
                "failed_count": 0,
                "initial_count":1, "survived_count":1, "scored_count":1,
                "requested_count":task["request"]["target_count"], "displayed_count":1,
            },
            candidate_errors=[],
        )
        yield build_terminal_event(
            task_id,
            task,
            event_id=next_event_id(task),
        )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/task/result/{task_id}")
async def get_task_result(task_id: str, request: Request):
    task = MOCK_TASKS.get(task_id)
    if task is None:
        return error_response(request, 404, "任务不存在", "TASK_NOT_FOUND")
    if task.get("status") in {"failed", "cancelled"}:
        task_error = task.get("error") or {}
        return error_response(
            request,
            409 if task.get("status") == "cancelled" else 503,
            task_error.get("message", "任务失败"),
            task_error.get("type", "MODEL_SERVICE_UNAVAILABLE"),
            retryable=bool(task_error.get("retryable", False)),
        )
    if not task.get("is_done"):
        return error_response(request, 409, "任务未完成", "TASK_NOT_READY")
    return api_response(
        request,
        200,
        "评估完成",
        {
            "task_id": task_id,
            "status": "succeeded",
            "top_candidates": task["results"],
            "summary": task["candidate_summary"],
            "errors": task["candidate_errors"],
        },
    )


@app.get("/api/v1/task/{task_id}")
async def get_task_status(task_id: str, request: Request):
    task = MOCK_TASKS.get(task_id)
    if task is None:
        return error_response(request, 404, "任务不存在", "TASK_NOT_FOUND")
    data = {
        "task_id": task_id,
        "status": task["status"],
        "stage": task["stage"],
        "progress": task["progress"],
        "msg": task["msg"],
    }
    if task.get("status") in {"failed", "cancelled"}:
        data["error"] = task.get("error")
    return api_response(request, 200, "操作成功", data)


@app.post("/api/v1/task/{task_id}/cancel")
async def cancel_task(task_id: str, request: Request):
    task = MOCK_TASKS.get(task_id)
    if task is None:
        return error_response(request, 404, "任务不存在", "TASK_NOT_FOUND")
    if task.get("is_done"):
        return error_response(
            request,
            409,
            "任务已经结束，无法取消",
            "TASK_ALREADY_FINISHED",
        )
    task.update(
        {
            "status": "cancelled",
            "is_done": True,
            "msg": "任务已取消",
            "error": {
                "type": "TASK_CANCELLED",
                "message": "任务已由用户取消",
                "retryable": False,
            },
        }
    )
    return api_response(
        request,
        202,
        "取消请求已接收",
        {"task_id": task_id, "status": "cancelled"},
    )


@app.post("/api/v1/task/retry/{task_id}")
async def retry_task(
    task_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
):
    source = MOCK_TASKS.get(task_id)
    if source is None:
        return error_response(request, 404, "任务不存在", "TASK_NOT_FOUND")
    source_error = source.get("error") or {}
    if source.get("status") != "failed" or not source_error.get("retryable"):
        return error_response(
            request,
            409,
            "当前任务不可重试",
            "TASK_NOT_RETRYABLE",
        )
    source_request = source["request"]
    new_id, new_task = _new_task(
        source_request["jd_text"],
        source_request["target_count"],
        retry_of=task_id,
    )
    return api_response(
        request,
        202,
        "已创建重试任务",
        {
            "task_id": new_id,
            "retry_of": task_id,
            "status": new_task["status"],
            "created_at": new_task["created_at"],
        },
    )
