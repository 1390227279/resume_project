import json
import os
import tempfile
import threading
from collections.abc import Mapping
from typing import Any


STATE_VERSION = 1
_SAVE_LOCK = threading.Lock()


def load_runtime_state(
    path: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if not os.path.isfile(path):
        return {}, {}

    with open(path, encoding="utf-8") as state_file:
        payload = json.load(state_file)
    if not isinstance(payload, dict) or payload.get("version") != STATE_VERSION:
        raise ValueError("不支持的运行状态文件格式")

    tasks = payload.get("tasks")
    batches = payload.get("batches")
    if not isinstance(tasks, dict) or not isinstance(batches, dict):
        raise ValueError("运行状态文件内容不合法")

    safe_tasks = {
        task_id: dict(task)
        for task_id, task in tasks.items()
        if isinstance(task_id, str)
        and task_id.startswith("TASK_")
        and isinstance(task, dict)
    }
    safe_batches = {
        batch_id: dict(batch)
        for batch_id, batch in batches.items()
        if isinstance(batch_id, str)
        and batch_id.startswith("BATCH_")
        and isinstance(batch, dict)
    }
    return safe_tasks, safe_batches


def save_runtime_state(
    path: str,
    tasks: Mapping[str, Mapping[str, Any]],
    batches: Mapping[str, Mapping[str, Any]],
    max_tasks: int = 200,
    max_batches: int = 200,
) -> None:
    with _SAVE_LOCK:
        task_items = sorted(
            list(tasks.items()),
            key=lambda item: str(item[1].get("created_at", "")),
        )
        if max_tasks > 0:
            task_items = task_items[-max_tasks:]
        batch_items = list(batches.items())
        if max_batches > 0:
            batch_items = batch_items[-max_batches:]

        payload = {
            "version": STATE_VERSION,
            "tasks": {
                task_id: dict(task)
                for task_id, task in task_items
            },
            "batches": {
                batch_id: dict(batch)
                for batch_id, batch in batch_items
            },
        }

        parent_dir = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent_dir, exist_ok=True)
        temp_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent_dir,
                prefix=".runtime_state_",
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_path = temp_file.name
                json.dump(
                    payload,
                    temp_file,
                    ensure_ascii=True,
                    sort_keys=True,
                )
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
