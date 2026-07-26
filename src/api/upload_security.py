import hashlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from fastapi import UploadFile


PDF_CONTENT_TYPE = "application/pdf"
PDF_SIGNATURE = b"%PDF-"
UPLOAD_CHUNK_SIZE = 1024 * 1024


class UploadValidationError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class SavedUpload:
    source_filename: str
    internal_filename: str
    path: str
    size_bytes: int
    sha256: str


def configured_non_negative_int(name: str, default: int = 0) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError:
        return 0
    return max(value, 0)


def safe_display_filename(filename: str | None) -> str:
    if not filename:
        return ""
    return filename.replace("\\", "/").rsplit("/", 1)[-1][:255]


def validate_upload_metadata(filename: str | None, content_type: str | None) -> str:
    if not filename or len(filename) > 255:
        raise UploadValidationError("UNSAFE_FILENAME")
    if any(ord(character) < 32 or ord(character) == 127 for character in filename):
        raise UploadValidationError("UNSAFE_FILENAME")
    if "/" in filename or "\\" in filename:
        raise UploadValidationError("UNSAFE_FILENAME")
    if Path(filename).name != filename:
        raise UploadValidationError("UNSAFE_FILENAME")
    if Path(filename).suffix.lower() != ".pdf":
        raise UploadValidationError("UNSUPPORTED_FILE_TYPE")
    if content_type != PDF_CONTENT_TYPE:
        raise UploadValidationError("UNSUPPORTED_FILE_TYPE")
    return filename


def _create_internal_file(root: Path) -> tuple[str, Path, BinaryIO]:
    for _ in range(3):
        internal_filename = f"RESUME_{uuid.uuid4().hex.upper()}.pdf"
        target = (root / internal_filename).resolve()
        if target.parent != root:
            raise UploadValidationError("UNSAFE_STORAGE_PATH")
        try:
            return internal_filename, target, target.open("xb")
        except FileExistsError:
            continue
    raise RuntimeError("无法生成唯一的简历内部文件名")


async def save_pdf_upload(
    upload: UploadFile,
    storage_root: str,
    max_size_bytes: int = 0,
) -> SavedUpload:
    source_filename = validate_upload_metadata(upload.filename, upload.content_type)
    signature = await upload.read(len(PDF_SIGNATURE))
    if signature != PDF_SIGNATURE:
        raise UploadValidationError("INVALID_PDF_FILE")
    if max_size_bytes > 0 and len(signature) > max_size_bytes:
        raise UploadValidationError("FILE_TOO_LARGE")

    root = Path(storage_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    internal_filename, target, target_file = _create_internal_file(root)
    size_bytes = len(signature)
    digest = hashlib.sha256()
    digest.update(signature)

    try:
        with target_file:
            target_file.write(signature)
            while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
                size_bytes += len(chunk)
                if max_size_bytes > 0 and size_bytes > max_size_bytes:
                    raise UploadValidationError("FILE_TOO_LARGE")
                target_file.write(chunk)
                digest.update(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise

    return SavedUpload(
        source_filename=source_filename,
        internal_filename=internal_filename,
        path=str(target),
        size_bytes=size_bytes,
        sha256=digest.hexdigest(),
    )
