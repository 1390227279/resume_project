import json
from typing import Any, Mapping


STAGE_NAMES = {
    0: "initializing",
    1: "recall",
    2: "ocr",
    3: "decision",
    4: "completed",
}


def stage_name(stage: Any) -> str:
    if isinstance(stage, str):
        return stage
    return STAGE_NAMES.get(stage, "initializing")


def encode_sse_event(event: str, payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def build_progress_event(task_id: str, task: Mapping[str, Any]) -> str:
    stage = task.get("stage", 0)
    survived_count = 100 if isinstance(stage, int) and stage > 1 else 5000
    payload = {
        "task_id": task_id,
        "status": task.get("status", "running"),
        "stage": stage_name(stage),
        "progress": task.get("progress", 0),
        "msg": task.get("msg", ""),
        "pool_stats": {"survived_count": survived_count},
    }
    return encode_sse_event("progress", payload)


def build_terminal_event(task_id: str, task: Mapping[str, Any]) -> str:
    if task.get("status") == "failed":
        payload = {
            "task_id": task_id,
            "status": "failed",
            "stage": stage_name(task.get("stage", 0)),
            "progress": task.get("progress", 0),
            "error": task.get("error") or {
                "type": "INTERNAL_ERROR",
                "message": "任务处理失败",
                "retryable": False,
            },
        }
        return encode_sse_event("failed", payload)

    payload = {
        "task_id": task_id,
        "status": "succeeded",
        "progress": 100,
        "result_url": f"/api/v1/task/result/{task_id}",
    }
    if task.get("candidate_summary") is not None:
        payload["summary"] = task["candidate_summary"]
    return encode_sse_event("completed", payload)
