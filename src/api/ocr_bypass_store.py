import json
import os
import tempfile
from pathlib import Path
from typing import Iterable


def _safe_internal_resume_id(value: object) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 255:
        return None
    if "/" in value or "\\" in value or Path(value).name != value:
        return None
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        return None
    if Path(value).suffix.lower() not in {".pdf", ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        return None
    return value


def load_ocr_bypass_ids(path: str, raw_resume_dir: str) -> set[str]:
    """恢复无法通过文字层召回、需要直接进入 OCR 的简历 ID。"""
    if not os.path.isfile(path):
        return set()

    with open(path, encoding="utf-8") as bypass_file:
        payload = json.load(bypass_file)
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("不支持的 OCR 旁路清单格式")

    raw_ids = payload.get("resume_ids")
    if not isinstance(raw_ids, list):
        raise ValueError("OCR 旁路清单内容不合法")

    restored_ids: set[str] = set()
    for raw_id in raw_ids:
        resume_id = _safe_internal_resume_id(raw_id)
        if (
            resume_id is not None
            and os.path.isfile(os.path.join(raw_resume_dir, resume_id))
        ):
            restored_ids.add(resume_id)
    return restored_ids


def save_ocr_bypass_ids(path: str, resume_ids: Iterable[str]) -> None:
    """以原子替换方式保存 OCR 旁路清单。"""
    safe_ids = []
    for raw_id in resume_ids:
        resume_id = _safe_internal_resume_id(raw_id)
        if resume_id is None:
            raise ValueError("OCR 旁路清单包含不合法的简历 ID")
        safe_ids.append(resume_id)

    parent_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent_dir, exist_ok=True)
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent_dir,
            prefix=".ocr_bypass_",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name
            json.dump(
                {
                    "version": 1,
                    "resume_ids": sorted(set(safe_ids)),
                },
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
