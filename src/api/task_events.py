import json
from typing import Any, Mapping, MutableMapping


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


def encode_sse_event(
    event: str,
    payload: Mapping[str, Any],
    event_id: int | None = None,
) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    id_line = f"id: {event_id}\n" if event_id is not None else ""
    return f"{id_line}event: {event}\ndata: {data}\n\n"


def next_event_id(task: MutableMapping[str, Any]) -> int:
    event_id = int(task.get("event_sequence", 0)) + 1
    task["event_sequence"] = event_id
    return event_id


def build_progress_event(
    task_id: str,
    task: Mapping[str, Any],
    event_id: int | None = None,
) -> str:
    stage = task.get("stage", 0)
    stage_index = stage if isinstance(stage, int) else {
        name: index for index, name in STAGE_NAMES.items()
    }.get(stage, 0)
    payload = {
        "task_id": task_id,
        "status": task.get("status", "running"),
        "stage": stage_name(stage),
        "stage_index": stage_index,
        "stage_total": 3,
        "progress": task.get("progress", 0),
        "msg": task.get("msg", ""),
    }
    if task.get("pool_stats") is not None:
        payload["pool_stats"] = dict(task["pool_stats"])
    return encode_sse_event("progress", payload, event_id=event_id)


def build_heartbeat_event(
    task_id: str,
    timestamp: str,
    event_id: int | None = None,
) -> str:
    return encode_sse_event(
        "heartbeat",
        {"task_id": task_id, "timestamp": timestamp},
        event_id=event_id,
    )


def build_terminal_event(
    task_id: str,
    task: Mapping[str, Any],
    event_id: int | None = None,
) -> str:
    if task.get("status") == "cancelled":
        payload = {
            "task_id": task_id,
            "status": "cancelled",
            "stage": stage_name(task.get("stage", 0)),
            "progress": task.get("progress", 0),
            "error": task.get("error") or {
                "type": "TASK_CANCELLED",
                "message": "任务已取消",
                "retryable": False,
            },
        }
        return encode_sse_event("cancelled", payload, event_id=event_id)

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
        return encode_sse_event("failed", payload, event_id=event_id)

    payload = {
        "task_id": task_id,
        "status": "succeeded",
        "progress": 100,
        "result_url": f"/api/v1/task/result/{task_id}",
    }
    if task.get("candidate_summary") is not None:
        payload["summary"] = task["candidate_summary"]
    return encode_sse_event("completed", payload, event_id=event_id)
