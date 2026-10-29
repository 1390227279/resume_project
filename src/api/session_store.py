import json
import os
import re
import tempfile
import threading
from collections.abc import Mapping
from typing import Any


STATE_VERSION = 1
SESSION_ID_PATTERN = re.compile(r"^SESSION_[0-9A-F]{32}$")
_SAVE_LOCK = threading.Lock()


def valid_session_id(value: object) -> bool:
    return isinstance(value, str) and SESSION_ID_PATTERN.fullmatch(value) is not None


def load_session_state(
    path: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    if not os.path.isfile(path):
        return {}, {}

    with open(path, encoding="utf-8") as state_file:
        payload = json.load(state_file)
    if not isinstance(payload, dict) or payload.get("version") != STATE_VERSION:
        raise ValueError("不支持的会话状态文件格式")

    raw_sessions = payload.get("sessions")
    raw_owners = payload.get("resume_owners")
    if not isinstance(raw_sessions, dict) or not isinstance(raw_owners, dict):
        raise ValueError("会话状态文件内容不合法")

    sessions = {
        session_id: dict(session)
        for session_id, session in raw_sessions.items()
        if valid_session_id(session_id) and isinstance(session, dict)
    }
    owners = {
        resume_id: session_id
        for resume_id, session_id in raw_owners.items()
        if (
            isinstance(resume_id, str)
            and resume_id.startswith("RESUME_")
            and os.path.splitext(resume_id)[1].lower() in {".pdf", ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
            and valid_session_id(session_id)
            and session_id in sessions
        )
    }
    return sessions, owners


def save_session_state(
    path: str,
    sessions: Mapping[str, Mapping[str, Any]],
    resume_owners: Mapping[str, str],
) -> None:
    with _SAVE_LOCK:
        # Snapshot only after acquiring the writer lock. A queued upload writer
        # must observe a newer reset intent rather than overwrite it with an
        # older snapshot captured while another writer was still committing.
        safe_sessions = {
            session_id: dict(session)
            for session_id, session in sessions.items()
            if valid_session_id(session_id)
        }
        safe_owners = {
            resume_id: session_id
            for resume_id, session_id in resume_owners.items()
            if (
                isinstance(resume_id, str)
                and resume_id.startswith("RESUME_")
                and os.path.splitext(resume_id)[1].lower() in {".pdf", ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
                and session_id in safe_sessions
            )
        }
        payload = {
            "version": STATE_VERSION,
            "sessions": safe_sessions,
            "resume_owners": safe_owners,
        }
        parent_dir = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent_dir, exist_ok=True)
        temp_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent_dir,
                prefix=".session_state_",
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
