"""CPU-only image/PDF/ZIP intake. Archive paths are metadata, never disk paths."""
import asyncio
import hashlib
import os
import re
import shutil
import stat
import tempfile
import uuid
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from src.api.upload_security import SavedUpload, UploadValidationError

MEDIA = {".pdf": "application/pdf", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp",
         ".tif": "image/tiff", ".tiff": "image/tiff"}
IMAGE_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP",
                 "image/bmp": "BMP", "image/tiff": "TIFF"}
CHUNK = 1024 * 1024


def valid_request_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def limit(name, default):
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


@dataclass(frozen=True)
class Limits:
    file_bytes: int = 10 * CHUNK
    files: int = 100
    archive_bytes: int = 100 * CHUNK
    request_bytes: int = 200 * CHUNK
    unpacked_bytes: int = 500 * CHUNK
    entries: int = 1000
    pixels: int = 40000000

    @classmethod
    def configured(cls, gateway):
        return cls(file_bytes=gateway.MAX_FILE_SIZE_BYTES or 10 * CHUNK,
                   files=gateway.MAX_FILES_PER_BATCH or 100,
                   archive_bytes=limit("RESUME_MAX_ARCHIVE_SIZE_MB", 100) * CHUNK,
                   request_bytes=limit("RESUME_MAX_UPLOAD_REQUEST_MB", 200) * CHUNK,
                   unpacked_bytes=limit("RESUME_MAX_UNCOMPRESSED_MB", 500) * CHUNK,
                   entries=limit("RESUME_MAX_ARCHIVE_ENTRIES", 1000),
                   pixels=limit("RESUME_MAX_IMAGE_PIXELS", 40000000))


def capabilities(gateway):
    cfg = Limits.configured(gateway)
    return {"upload_contract_version": 2, "upload_request_recovery_supported": True,
            "accepted_file_types": list(dict.fromkeys(MEDIA.values())) + ["application/zip"],
            "accepted_file_extensions": list(MEDIA) + [".zip"],
            "archive_limits": {"enabled": True, "max_archive_size_mb": cfg.archive_bytes // CHUNK,
                "max_request_size_mb": cfg.request_bytes // CHUNK,
                "max_uncompressed_size_mb": cfg.unpacked_bytes // CHUNK,
                "max_entries_per_batch": cfg.entries, "max_image_pixels": cfg.pixels,
                "allow_nested": False, "allow_encrypted": False},
            "upload_poll_interval_ms": 1000, "upload_poll_timeout_seconds": 900,
            "upload_request_timeout_seconds": 300}


def safe_path(value):
    if not value or len(value) > 1024 or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise UploadValidationError("UNSAFE_ARCHIVE_PATH")
    value = value.replace("\\", "/")
    parts = value.split("/")
    if value.startswith("/") or any(p in {".", ".."} or ":" in p for p in parts):
        raise UploadValidationError("UNSAFE_ARCHIVE_PATH")
    if any(len(p) > 255 for p in parts):
        raise UploadValidationError("UNSAFE_ARCHIVE_PATH")
    return str(PurePosixPath(value))


def outer_name(value):
    if not value or len(value) > 255 or "/" in value or "\\" in value:
        raise UploadValidationError("UNSAFE_FILENAME")
    try:
        return safe_path(value)
    except UploadValidationError:
        raise UploadValidationError("UNSAFE_FILENAME") from None


def metadata(gateway, resume_id):
    owner = gateway.RESUME_SESSION_OWNERS.get(resume_id)
    stored = gateway.ACTIVE_SESSIONS.get(owner, {}).get("resume_metadata", {}).get(resume_id, {})
    return {"source_relative_path": stored.get("source_relative_path",
                gateway.RESUME_SOURCE_FILENAMES.get(resume_id, resume_id)),
            "source_archive": stored.get("source_archive"),
            "media_type": stored.get("media_type", MEDIA.get(Path(resume_id).suffix.lower(),
                                                               "application/octet-stream"))}


def check_document(path, suffix, cfg):
    """Inspect actual bytes, not browser MIME; fully decode images before indexing."""
    from PIL import Image
    if suffix not in MEDIA:
        raise UploadValidationError("UNSUPPORTED_FILE_TYPE")
    if Path(path).stat().st_size > cfg.file_bytes:
        raise UploadValidationError("FILE_TOO_LARGE")
    if suffix == ".pdf":
        import fitz
        from src.api.document_image import PDFRenderLimitError, pdf_render_dimensions
        try:
            with open(path, "rb") as source:
                if source.read(5) != b"%PDF-":
                    raise ValueError("signature")
            with fitz.open(path) as doc:
                if not doc.is_pdf or doc.needs_pass or not len(doc):
                    raise ValueError("invalid PDF")
                pdf_render_dimensions(doc)
        except PDFRenderLimitError as error:
            raise UploadValidationError(error.reason) from None
        except Exception:
            raise UploadValidationError("INVALID_PDF_FILE") from None
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(path) as image:
                    if image.width * image.height > cfg.pixels:
                        raise UploadValidationError("IMAGE_TOO_LARGE")
                    if getattr(image, "n_frames", 1) != 1:
                        raise UploadValidationError("MULTIFRAME_IMAGE_UNSUPPORTED")
                    if image.format != IMAGE_FORMATS[MEDIA[suffix]]:
                        raise UploadValidationError("INVALID_IMAGE_FILE")
                    image.verify()
                with Image.open(path) as image:
                    image.load()
        except UploadValidationError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise UploadValidationError("IMAGE_TOO_LARGE") from None
        except Exception:
            raise UploadValidationError("INVALID_IMAGE_FILE") from None


def render_image(path, output_path):
    from PIL import Image, ImageOps
    try:
        file_mb = max(0, int(os.getenv("RESUME_MAX_FILE_SIZE_MB", "10"))) or 10
    except ValueError:
        file_mb = 10
    cfg = Limits(file_bytes=file_mb * CHUNK, pixels=limit("RESUME_MAX_IMAGE_PIXELS", 40000000))
    check_document(path, Path(path).suffix.lower(), cfg)
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        canvas = Image.new("RGB", image.size, "white")
        canvas.paste(image, mask=image.getchannel("A"))
        canvas.save(output_path, "PNG")


def item_for(relative_path, archive=None):
    return {"item_id": "ITEM_" + uuid.uuid4().hex.upper(), "resume_id": None,
            "source_filename": PurePosixPath(relative_path).name,
            "source_relative_path": relative_path, "source_archive": archive,
            "media_type": MEDIA.get(Path(relative_path).suffix.lower()),
            "status": "validating", "recall_mode": None, "reason": None}


def refresh_counts(batch):
    items = batch["items"]
    batch["discovered_count"] = len(items)
    batch["rejected"] = [dict(item, filename=item["source_filename"])
                         for item in items if item["status"] == "rejected"]
    batch["duplicates"] = [dict(item, filename=item["source_filename"])
                           for item in items if item["status"] == "duplicate"]
    batch["rejected_count"] = len(batch["rejected"])
    batch["duplicate_count"] = len(batch["duplicates"])


def inspect_item(path, item, cfg):
    try:
        check_document(path, Path(item["source_filename"]).suffix.lower(), cfg)
    except UploadValidationError as error:
        item.update(status="rejected", reason=error.reason)
    return path, item


def unpack_archive(source, name, directory, cfg, budget, stopped):
    """Stage the whole archive before registering any candidate (all-or-none safety)."""
    result = []
    try:
        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()
            budget["entries"] += len(entries)
            if budget["entries"] > cfg.entries:
                raise UploadValidationError("ARCHIVE_LIMIT_EXCEEDED")
            # Preflight all paths/links/encryption, including ignored metadata and directories.
            for entry in entries:
                safe_path(entry.orig_filename)
                kind = stat.S_IFMT(entry.external_attr >> 16)
                if kind not in {0, stat.S_IFREG, stat.S_IFDIR}:
                    raise UploadValidationError("UNSAFE_ARCHIVE_PATH")
                if entry.flag_bits & 1:
                    raise UploadValidationError("ENCRYPTED_ARCHIVE_UNSUPPORTED")
            for entry in sorted(entries, key=lambda e: safe_path(e.filename)):
                if stopped():
                    raise UploadValidationError("SESSION_EXPIRED")
                if entry.is_dir():
                    continue
                relative = safe_path(entry.filename)
                ignored = "__MACOSX" in PurePosixPath(relative).parts or PurePosixPath(relative).name == ".DS_Store"
                item = item_for(relative, name)
                suffix = Path(relative).suffix.lower()
                output = Path(directory) / uuid.uuid4().hex
                size = 0
                # Read every member, even rejected ones: limits measure actual inflated bytes.
                with archive.open(entry) as member, output.open("xb") as target:
                    while chunk := member.read(CHUNK):
                        if stopped():
                            raise UploadValidationError("SESSION_EXPIRED")
                        size += len(chunk)
                        budget["bytes"] += len(chunk)
                        if budget["bytes"] > cfg.unpacked_bytes:
                            raise UploadValidationError("ARCHIVE_LIMIT_EXCEEDED")
                        if size <= cfg.file_bytes and suffix in MEDIA and not ignored:
                            target.write(chunk)
                if ignored:
                    output.unlink()
                    budget["ignored"] += 1
                    continue
                if suffix not in MEDIA:
                    item.update(status="rejected", reason=("NESTED_ARCHIVE_UNSUPPORTED"
                                if suffix in {".zip", ".rar", ".7z"} else "UNSUPPORTED_FILE_TYPE"))
                elif size > cfg.file_bytes:
                    item.update(status="rejected", reason="FILE_TOO_LARGE")
                else:
                    inspect_item(output, item, cfg)
                result.append((output, item))
        return result
    except UploadValidationError:
        raise
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, OSError, ValueError):
        raise UploadValidationError("INVALID_ARCHIVE") from None


def process_sync(gateway, batch_id, sources, directory, cfg):
    batch = gateway.ACTIVE_BATCHES[batch_id]
    session_id = batch["session_id"]
    stopped = lambda: (session_id not in gateway.ACTIVE_SESSIONS or
                        any(gateway.ACTIVE_SESSIONS[session_id].get(key, False) for key in ("closing", "resetting")))
    prepared, saved = [], []
    budget = {"bytes": 0, "entries": 0, "ignored": 0}
    batch.update(status="running", phase="inspecting")
    try:
        for path, name in sources:
            if stopped():
                raise UploadValidationError("SESSION_EXPIRED")
            if Path(name).suffix.lower() == ".zip":
                batch["phase"] = "extracting"
                archive_result = {"archive_id": "ARCHIVE_" + uuid.uuid4().hex.upper(),
                                  "filename": name, "status": "running", "reason": None}
                batch["archive_results"].append(archive_result)
                try:
                    members = unpack_archive(path, name, directory, cfg, budget, stopped)
                    prepared.extend(members)
                    batch["items"].extend(item for _, item in members)
                    archive_result.update(status="succeeded" if members else "failed",
                                          reason=None if members else "EMPTY_ARCHIVE")
                except UploadValidationError as error:
                    archive_result.update(status="failed", reason=error.reason)
            else:
                item = item_for(name)
                prepared.append(inspect_item(path, item, cfg))
                batch["items"].append(item)
            refresh_counts(batch)
        batch["phase"] = "validating"
        known = {digest: rid for rid, digest in gateway.RESUME_FILE_HASHES.items()
                 if gateway.RESUME_SESSION_OWNERS.get(rid) == session_id}
        session_metadata = gateway.ACTIVE_SESSIONS.get(session_id, {}).setdefault("resume_metadata", {})
        for path, item in prepared:
            if stopped():
                raise UploadValidationError("SESSION_EXPIRED")
            if item["status"] == "rejected":
                continue
            with open(path, "rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(source)
            if digest in known:
                item.update(status="duplicate", reason="DUPLICATE_CONTENT", duplicate_of_resume_id=known[digest])
                continue
            if len(saved) >= cfg.files:
                item.update(status="rejected", reason="TOO_MANY_FILES")
                continue
            suffix = Path(item["source_filename"]).suffix.lower()
            rid = "RESUME_" + uuid.uuid4().hex.upper() + suffix
            target = Path(gateway.RAW_RESUME_DIR) / rid
            # Persist ownership intent before the file can leave staging. A
            # crash after the move must not leave private raw data ownerless.
            gateway.RESUME_SESSION_OWNERS[rid] = session_id
            session_metadata[rid] = {key: item[key] for key in ("source_relative_path", "source_archive", "media_type")}
            try:
                gateway.persist_session_state(strict=True)
                os.replace(path, target)
            except Exception:
                gateway.RESUME_SESSION_OWNERS.pop(rid, None)
                session_metadata.pop(rid, None)
                raise
            upload = SavedUpload(item["source_filename"], rid, str(target), target.stat().st_size, digest)
            saved.append(upload)
            known[digest] = rid
            item.update(resume_id=rid, status="queued")
            gateway.RESUME_SOURCE_FILENAMES[rid] = item["source_filename"]
        refresh_counts(batch)
        batch.update(total=len(saved), accepted_count=len(saved), total_is_final=True, phase="indexing")
        if saved:
            gateway._process_upload_batch_sync(batch_id, saved)
        else:
            batch.update(status="failed", processed=0, succeeded=0, failed=0)
        successful = gateway.OCR_BYPASS_RESUME_IDS | set(getattr(gateway.S1Engine.faiss_engine, "doc_ids", []))
        for item in batch["items"]:
            rid = item.get("resume_id")
            if rid:
                ok = rid in successful and gateway.RESUME_SESSION_OWNERS.get(rid) == session_id
                item.update(status="succeeded" if ok else "failed",
                            recall_mode=("ocr_bypass" if rid in gateway.OCR_BYPASS_RESUME_IDS else "faiss") if ok else None,
                            reason=None if ok else "INDEXING_FAILED")
                if not ok:
                    session_metadata.pop(rid, None)
            elif item["status"] == "duplicate" and item["duplicate_of_resume_id"] not in successful:
                item.update(status="rejected", reason="DUPLICATE_TARGET_FAILED")
        refresh_counts(batch)
        unattributed = [item for item in batch["items"] if item["status"] == "failed"]
        for error in batch["errors"]:
            match = next((item for item in unattributed
                          if item["source_filename"] == error.get("filename")), None)
            if match:
                error.update(item_id=match["item_id"], resume_id=match["resume_id"])
                unattributed.remove(match)
        batch["status"] = "succeeded" if batch["succeeded"] or batch["duplicates"] else "failed"
    except Exception as error:
        if saved:
            gateway._cleanup_unexpected_upload_batch(batch_id, saved)
            for upload in saved:
                gateway.ACTIVE_SESSIONS.get(session_id, {}).get("resume_metadata", {}).pop(upload.internal_filename, None)
        batch.update(status="failed", total_is_final=True, total=len(saved), accepted_count=len(saved))
        reason = error.reason if isinstance(error, UploadValidationError) else "BATCH_PROCESSING_FAILED"
        batch["errors"].append({"filename": "", "reason": reason})
        for item in batch["items"]:
            if item["status"] in {"queued", "validating", "indexing"}:
                item.update(status="failed", reason=reason)
    finally:
        batch.update(phase="completed", ignored_count=budget["ignored"])
        gateway.persist_runtime_state()
        gateway.persist_session_state()


def _digest(source):
    digest = hashlib.sha256()
    while chunk := source.read(CHUNK):
        digest.update(chunk)
    return digest.hexdigest()


async def run_batch(gateway, batch_id, sources, directory, cfg):
    try:
        # Serialise registration + indexing with existing S1 operations. Concurrent batches
        # see preceding batches' final dedup state, never a speculative duplicate target.
        async with gateway.S1_ENGINE_LOCK:
            task = asyncio.create_task(asyncio.to_thread(process_sync, gateway, batch_id, sources, directory, cfg))
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        batch = gateway.ACTIVE_BATCHES.get(batch_id)
        if batch and batch["status"] in {"queued", "running"}:
            batch.update(status="failed", phase="completed", total_is_final=True)
            batch["errors"].append({"filename": "", "reason": "BATCH_INTERRUPTED"})
        gateway.persist_runtime_state()


async def receive(gateway, request, background_tasks, files):
    session_id = gateway.active_session_id(request)
    if session_id is None:
        return gateway.session_required_response(request)
    if gateway.ACTIVE_SESSIONS[session_id].get("resetting"):
        return gateway.session_resetting_response(request)
    superseded = gateway.superseded_write_response(session_id, request)
    if superseded is not None:
        return superseded
    request_id = request.headers.get("x-upload-request-id")
    if request_id is not None:
        if not valid_request_id(request_id):
            return gateway.error_response(request=request, status_code=422,
                msg="上传请求编号不合法", error_type="INVALID_UPLOAD_REQUEST_ID")
        if any(batch.get("session_id") == session_id and batch.get("upload_request_id") == request_id
               for batch in gateway.ACTIVE_BATCHES.values()):
            return gateway.error_response(request=request, status_code=409,
                msg="上传请求已存在，请查询原请求状态", error_type="UPLOAD_REQUEST_ALREADY_EXISTS")
    cfg = Limits.configured(gateway)
    batch_id = "BATCH_" + uuid.uuid4().hex[:12].upper()
    batch = {"status": "running", "phase": "inspecting", "session_id": session_id,
             "upload_contract_version": 2,
             "total": 0, "processed": 0, "succeeded": 0, "failed": 0, "bypassed": 0,
             "items": [], "errors": [], "rejected": [], "duplicates": [], "archive_results": [],
             "discovered_count": 0, "accepted_count": 0, "rejected_count": 0,
             "duplicate_count": 0, "total_is_final": False}
    # Register before the first await so cleanup cannot remove an in-flight upload.
    gateway.ACTIVE_BATCHES[batch_id] = batch
    if request_id is not None:
        batch["upload_request_id"] = request_id
    directory = None
    sources, rejected, total_bytes, scheduled = [], [], 0, False
    try:
        root = Path(gateway.RAW_RESUME_DIR)
        root.mkdir(parents=True, exist_ok=True)
        directory = tempfile.mkdtemp(prefix=".upload-", dir=root)
        batch["_staging_name"] = Path(directory).name
        if request_id is not None:
            gateway.persist_runtime_state(strict=True)
        for upload in files:
            superseded = gateway.superseded_write_response(session_id, request)
            if superseded is not None:
                return superseded
            if any(gateway.ACTIVE_SESSIONS.get(session_id, {}).get(key, False) for key in ("closing", "resetting")):
                return gateway.error_response(request=request, status_code=401,
                    msg="临时会话已结束", error_type="SESSION_EXPIRED")
            name = gateway.safe_display_filename(upload.filename)
            try:
                name = outer_name(upload.filename)
                suffix = Path(name).suffix.lower()
                if suffix not in MEDIA and suffix != ".zip":
                    raise UploadValidationError("UNSUPPORTED_FILE_TYPE")
                allowed = set(MEDIA.values()) | {"application/zip", "application/x-zip-compressed", "", "application/octet-stream"}
                mime = upload.content_type or ""
                if mime not in allowed or (mime not in {"", "application/octet-stream"} and
                    mime != MEDIA.get(suffix) and not (suffix == ".zip" and mime in {"application/zip", "application/x-zip-compressed"})):
                    raise UploadValidationError("UNSUPPORTED_FILE_TYPE")
                destination = Path(directory) / uuid.uuid4().hex
                size = 0
                with destination.open("xb") as target:
                    while chunk := await upload.read(CHUNK):
                        superseded = gateway.superseded_write_response(session_id, request)
                        if superseded is not None:
                            return superseded
                        if any(gateway.ACTIVE_SESSIONS.get(session_id, {}).get(key, False) for key in ("closing", "resetting")):
                            return gateway.error_response(request=request, status_code=401,
                                msg="临时会话已结束", error_type="SESSION_EXPIRED")
                        size += len(chunk)
                        total_bytes += len(chunk)
                        if total_bytes > cfg.request_bytes:
                            return gateway.error_response(request=request, status_code=413,
                                msg="上传总大小超过限制", error_type="UPLOAD_REQUEST_TOO_LARGE")
                        if size > (cfg.archive_bytes if suffix == ".zip" else cfg.file_bytes):
                            raise UploadValidationError("ARCHIVE_TOO_LARGE" if suffix == ".zip" else "FILE_TOO_LARGE")
                        target.write(chunk)
                sources.append((destination, name))
            except UploadValidationError as error:
                item = item_for(name or "unknown")
                item.update(status="rejected", reason=error.reason)
                batch["items"].append(item)
                rejected.append(dict(item, filename=name))
        if not sources:
            return gateway.error_response(request=request, status_code=422,
                msg="所有文件均被拒绝", error_type="VALIDATION_ERROR", details=rejected)
        refresh_counts(batch)
        batch["status"] = "queued"
        gateway.persist_runtime_state(strict=request_id is not None)
        background_tasks.add_task(run_batch, gateway, batch_id, sources, directory, cfg)
        scheduled = True
        return gateway.api_response(request=request, status_code=202,
            msg="文件已接收，正在检查简历", data={"batch_id": batch_id, "accepted_count": 0,
                "rejected": rejected, "acceptance_pending": True, "upload_contract_version": 2})
    finally:
        for upload in files:
            if hasattr(upload, "close"):
                await upload.close()
        if not scheduled:
            if request_id is not None:
                batch.update(status="failed", phase="completed", total_is_final=True)
                refresh_counts(batch)
                batch["errors"].append({"filename": "", "reason": "UPLOAD_NOT_ACCEPTED"})
                gateway.persist_runtime_state()
            else:
                gateway.ACTIVE_BATCHES.pop(batch_id, None)
            if directory is not None:
                shutil.rmtree(directory, ignore_errors=True)


def cleanup_staging(gateway, batch):
    """Remove only this batch's generated direct child, never a client-supplied path."""
    name = batch.get("_staging_name", "")
    root = Path(gateway.RAW_RESUME_DIR).resolve()
    if name.startswith(".upload-") and Path(name).name == name:
        target = (root / name).resolve()
        if target.parent == root:
            shutil.rmtree(target, ignore_errors=True)


class UploadBodyLimitMiddleware:
    """Bound bytes before multipart parsing, including chunked requests."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/api/v1/database/upload":
            return await self.app(scope, receive, send)
        from fastapi import Request
        from src.api.api_contract import error_response
        maximum = limit("RESUME_MAX_UPLOAD_REQUEST_MB", 200) * CHUNK
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            declared = 0
        response = error_response(request=Request(scope), status_code=413,
            msg="上传总大小超过限制", error_type="UPLOAD_REQUEST_TOO_LARGE")
        if declared > maximum:
            return await response(scope, receive, send)
        count, exceeded = 0, False
        async def bounded_receive():
            nonlocal count, exceeded
            message = await receive()
            count += len(message.get("body", b""))
            if count > maximum:
                exceeded = True
                from starlette.exceptions import HTTPException
                raise HTTPException(413, "上传总大小超过限制")
            return message
        async def bounded_send(message):
            # Starlette may translate multipart errors to 400. Keep the public 413 contract.
            if exceeded:
                return
            await send(message)
        try:
            await self.app(scope, bounded_receive, bounded_send)
        finally:
            if exceeded:
                await response(scope, receive, send)
