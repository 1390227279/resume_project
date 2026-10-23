import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _safe_resume_id(value: object) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 255:
        return None
    if "/" in value or "\\" in value or Path(value).name != value:
        return None
    if Path(value).suffix.lower() not in {".pdf", ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        return None
    return value


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source_file:
        while chunk := source_file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_resume_hashes(
    path: str,
    raw_resume_dir: str,
    allowed_resume_ids: Iterable[str],
) -> dict[str, str]:
    allowed_ids = set(allowed_resume_ids)
    if not os.path.isfile(path):
        return {}

    with open(path, encoding="utf-8") as hash_file:
        payload = json.load(hash_file)
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("不支持的简历指纹文件格式")

    raw_hashes = payload.get("resume_hashes")
    if not isinstance(raw_hashes, dict):
        raise ValueError("简历指纹文件内容不合法")

    hashes: dict[str, str] = {}
    for raw_resume_id, raw_digest in raw_hashes.items():
        resume_id = _safe_resume_id(raw_resume_id)
        if (
            resume_id is not None
            and resume_id in allowed_ids
            and isinstance(raw_digest, str)
            and SHA256_PATTERN.fullmatch(raw_digest)
            and os.path.isfile(os.path.join(raw_resume_dir, resume_id))
        ):
            hashes[resume_id] = raw_digest
    return hashes


def save_resume_hashes(
    path: str,
    resume_hashes: Mapping[str, str],
) -> None:
    safe_hashes: dict[str, str] = {}
    for raw_resume_id, raw_digest in resume_hashes.items():
        resume_id = _safe_resume_id(raw_resume_id)
        if resume_id is None or not SHA256_PATTERN.fullmatch(raw_digest):
            raise ValueError("简历指纹包含不合法的记录")
        safe_hashes[resume_id] = raw_digest

    parent_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent_dir, exist_ok=True)
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent_dir,
            prefix=".resume_hashes_",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name
            json.dump(
                {
                    "version": 1,
                    "resume_hashes": safe_hashes,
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
