import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Mapping


def _safe_source_filename(value: object) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 255:
        return None
    if "/" in value or "\\" in value or Path(value).name != value:
        return None
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        return None
    return value


def load_source_filename_map(
    path: str,
    indexed_doc_ids: Iterable[str],
) -> dict[str, str]:
    allowed_ids = set(indexed_doc_ids)
    if not os.path.isfile(path):
        return {}

    with open(path, encoding="utf-8") as mapping_file:
        payload = json.load(mapping_file)
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("不支持的源文件名映射格式")

    raw_mapping = payload.get("source_filenames")
    if not isinstance(raw_mapping, dict):
        raise ValueError("源文件名映射内容不合法")

    mapping: dict[str, str] = {}
    for internal_id, source_filename in raw_mapping.items():
        safe_filename = _safe_source_filename(source_filename)
        if (
            isinstance(internal_id, str)
            and internal_id in allowed_ids
            and safe_filename is not None
        ):
            mapping[internal_id] = safe_filename
    return mapping


def save_source_filename_map(
    path: str,
    source_filenames: Mapping[str, str],
    indexed_doc_ids: Iterable[str],
) -> None:
    allowed_ids = set(indexed_doc_ids)
    persisted_mapping: dict[str, str] = {}
    for internal_id, source_filename in source_filenames.items():
        safe_filename = _safe_source_filename(source_filename)
        if internal_id in allowed_ids and safe_filename is not None:
            persisted_mapping[internal_id] = safe_filename

    parent_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent_dir, exist_ok=True)
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent_dir,
            prefix=".source_filenames_",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name
            json.dump(
                {
                    "version": 1,
                    "source_filenames": persisted_mapping,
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
