import uvicorn
import asyncio
import uuid
import os
import tempfile
import shutil
import time
import threading
from types import SimpleNamespace
from datetime import datetime, timezone
import fitz  # PyMuPDF
from PIL import Image  # 引入图像处理库，用于拼接长图
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request, UploadFile, File
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from typing import Dict, Any
from contextlib import asynccontextmanager

from src.utils.logger import logger
from src.utils.gpu_monitor import VRAMMonitor
from src.api.api_contract import (
    REQUEST_ID_HEADER,
    api_response,
    ensure_request_id,
    error_response,
    http_error_response,
    validation_error_response,
)
from src.api.candidate_processing import (
    aggregate_candidate_error,
    build_candidate_failure,
    candidate_summary,
    ocr_page_regions,
    pdf_strip_fallback,
    prefer_native_pdf_text,
    scaled_progress,
)
from src.api.model_contract import (
    QWEN_FALLBACK_SOURCE,
    S2ExtractionResult,
    combine_s2_results,
)
from src.api.schemas import TaskSubmitRequest, CandidateData
from src.api.input_limits import MAX_JD_UTF8_BYTES
from src.api.document_image import render_document
from src.api import upload_v2


def upload_context():
    return SimpleNamespace(**globals())
from src.api.services.ocr_client import AIModelClient, AIModelServiceError
from src.api.source_filename_store import (
    load_source_filename_map,
    save_source_filename_map,
)
from src.api.ocr_bypass_store import (
    load_ocr_bypass_ids,
    save_ocr_bypass_ids,
)
from src.api.resume_hash_store import (
    load_resume_hashes,
    save_resume_hashes,
    sha256_file,
)
from src.api.runtime_state_store import (
    load_runtime_state,
    save_runtime_state,
)
from src.api.session_store import (
    load_session_state,
    save_session_state,
    valid_session_id,
)
from src.api.system_status import collect_service_status
from src.api.task_events import (
    build_heartbeat_event,
    build_progress_event,
    build_terminal_event,
    next_event_id,
    stage_name,
)


RADAR_DIMENSION_ORDER = (
    "technical",
    "experience",
    "education",
    "communication",
    "leadership",
    "stability",
)


def _radar_dimension_weights() -> dict[str, float]:
    """Read six-dimension weights without changing the public score contract.

    The current project has no separate persisted weight file, so all six
    dimensions default to equal weight. Each value can be overridden through
    RESUME_RADAR_WEIGHT_<DIMENSION> when the team later fixes official weights.
    """
    weights = {}
    for dimension in RADAR_DIMENSION_ORDER:
        env_name = f"RESUME_RADAR_WEIGHT_{dimension.upper()}"
        try:
            value = float(os.getenv(env_name, "1"))
        except ValueError:
            value = 1.0
        weights[dimension] = value if value >= 0 else 0.0
    if not any(weights.values()):
        return {dimension: 1.0 for dimension in RADAR_DIMENSION_ORDER}
    return weights


def _radar_weighted_score(ai_evaluation: dict[str, Any]) -> float:
    radar = ai_evaluation.get("radar_dimensions") or {}
    weights = _radar_dimension_weights()
    total_weight = sum(weights.values())
    weighted_sum = sum(
        weights[dimension] * float(radar.get(dimension, 0) or 0)
        for dimension in RADAR_DIMENSION_ORDER
    )
    return weighted_sum / total_weight if total_weight else 0.0


def candidate_sort_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
    """Deterministic ranking: overall, weighted radar, radar vector, ID."""
    evaluation = candidate.get("ai_evaluation") or {}
    overall_score = int(evaluation.get("overall_score", 0) or 0)
    radar = evaluation.get("radar_dimensions") or {}
    radar_vector = tuple(
        -int(radar.get(dimension, 0) or 0)
        for dimension in RADAR_DIMENSION_ORDER
    )
    return (
        -overall_score,
        -_radar_weighted_score(evaluation),
        *radar_vector,
        str(candidate.get("resume_id", "")),
    )
from src.api.upload_security import (
    UploadValidationError,
    configured_non_negative_int,
    safe_display_filename,
)

from src.stage1_recall.extractor import PDFExtractor
from src.stage1_recall.vectorizer import ResumeVectorizer
from src.stage1_recall.faiss_engine import FAISSEngine

ACTIVE_TASKS: Dict[str, Dict[str, Any]] = {}
ACTIVE_BATCHES: Dict[str, Dict[str, Any]] = {}
ACTIVE_PIPELINE_TASKS: Dict[str, asyncio.Task] = {}
ACTIVE_SESSIONS: Dict[str, Dict[str, Any]] = {}
RESUME_SOURCE_FILENAMES: Dict[str, str] = {}
OCR_BYPASS_RESUME_IDS: set[str] = set()
RESUME_FILE_HASHES: Dict[str, str] = {}
RESUME_SESSION_OWNERS: Dict[str, str] = {}
PENDING_UPLOAD_HASHES: Dict[tuple[str, str], str] = {}
S1_ENGINE_LOCK = asyncio.Lock()
EXTRACTION_CACHE: dict[tuple[str, str, str], dict] = {}
EXTRACTION_CONFIG_VERSION = "v3-longimage-3072-20261022"
UPLOAD_STATE_LOCK = asyncio.Lock()
SESSION_CLEANUP_TASK: asyncio.Task | None = None
SESSION_CLEANUP_LOCKS: dict[str, asyncio.Lock] = {}
SESSION_HEADER = "X-Resume-Session-ID"
RAW_RESUME_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/raw_resumes"))
VECTOR_DB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/vector_db"))
FAISS_INDEX_PATH = os.path.join(VECTOR_DB_DIR, "faiss_index.bin")
SOURCE_FILENAME_MAP_PATH = os.path.join(VECTOR_DB_DIR, "source_filenames.json")
OCR_BYPASS_PATH = os.path.join(VECTOR_DB_DIR, "ocr_bypass.json")
RESUME_HASH_PATH = os.path.join(VECTOR_DB_DIR, "resume_hashes.json")
RUNTIME_STATE_PATH = os.path.join(VECTOR_DB_DIR, "runtime_state.json")
SESSION_STATE_PATH = os.path.join(VECTOR_DB_DIR, "session_state.json")
MAX_FILE_SIZE_MB = configured_non_negative_int("RESUME_MAX_FILE_SIZE_MB", default=10)
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_FILES_PER_BATCH = configured_non_negative_int("RESUME_MAX_FILES_PER_BATCH", default=100)
TASK_TIMEOUT_SECONDS = configured_non_negative_int("TASK_TIMEOUT_SECONDS", default=14400)
MAX_CONCURRENT_TASKS = max(
    configured_non_negative_int("RESUME_MAX_CONCURRENT_TASKS", default=1),
    1,
)
MAX_QUEUED_TASKS = configured_non_negative_int(
    "RESUME_MAX_QUEUED_TASKS",
    default=10,
)
MAX_PERSISTED_TASKS = max(
    configured_non_negative_int("RESUME_MAX_PERSISTED_TASKS", default=200),
    1,
)
SESSION_TTL_SECONDS = max(
    configured_non_negative_int("RESUME_SESSION_TTL_SECONDS", default=1800),
    60,
)
SESSION_RELEASE_GRACE_SECONDS = max(
    configured_non_negative_int(
        "RESUME_SESSION_RELEASE_GRACE_SECONDS",
        default=15,
    ),
    5,
)
SESSION_CLEANUP_INTERVAL_SECONDS = max(
    configured_non_negative_int(
        "RESUME_SESSION_CLEANUP_INTERVAL_SECONDS",
        default=5,
    ),
    1,
)
TASK_EXECUTION_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_TASKS)
SSE_POLL_SECONDS = 0.5
SSE_HEARTBEAT_SECONDS = 15.0
OCR_PAGE_MODE = os.getenv("RESUME_OCR_PAGE_MODE", "full").strip().lower()
if OCR_PAGE_MODE not in {"full", "thirds"}:
    OCR_PAGE_MODE = "full"

class S1Engine:
    extractor = None
    vectorizer = None
    faiss_engine = None


def recall_snapshot_exists() -> bool:
    # Version 2 commits vectors and IDs in the metadata snapshot itself.
    return os.path.isfile(FAISS_INDEX_PATH) or os.path.isfile(FAISS_INDEX_PATH + ".meta.json")


PERSISTENCE_SAVE_LOCK = threading.RLock()
PERSISTENCE_FAILURES: set[str] = set()


class StatePersistenceError(OSError):
    pass


def storage_unavailable_response(request: Request):
    return error_response(request=request, status_code=503,
        msg="状态存储不可用，请等待存储恢复后查询；不要重复提交",
        error_type="PERSISTENCE_UNAVAILABLE", retryable=False)


def persist_runtime_state(*, strict: bool = False) -> None:
    with PERSISTENCE_SAVE_LOCK:
        try:
            save_runtime_state(RUNTIME_STATE_PATH, ACTIVE_TASKS, ACTIVE_BATCHES,
                               max_tasks=MAX_PERSISTED_TASKS, max_batches=MAX_PERSISTED_TASKS)
            PERSISTENCE_FAILURES.discard("runtime")
        except Exception as error:
            PERSISTENCE_FAILURES.add("runtime")
            logger.error(f"[运行状态保存失败] error_type={type(error).__name__}")
            if strict:
                raise StatePersistenceError("状态存储不可用") from error


def update_task_record(task_id: str, **updates: Any) -> dict[str, Any]:
    task = ACTIVE_TASKS[task_id]
    with PERSISTENCE_SAVE_LOCK:
        task.update(updates)
        try:
            persist_runtime_state(strict=True)
        except Exception as error:
            task.update(status="failed", is_done=True, results=[], msg="状态保存失败，任务未完成",
                        error={"type": "PERSISTENCE_UNAVAILABLE", "message": "状态保存失败，任务未完成", "retryable": False})
            raise StatePersistenceError("状态存储不可用") from error
    return task


def _restore_runtime_state() -> None:
    try:
        restored_tasks, restored_batches = load_runtime_state(
            RUNTIME_STATE_PATH
        )
    except Exception as error:
        logger.error(
            "[运行状态恢复失败] "
            f"error_type={type(error).__name__}"
        )
        return

    recovered = False
    for task in restored_tasks.values():
        if task.get("status") in {"queued", "running"}:
            task.update(
                {
                    "status": "failed",
                    "is_done": True,
                    "msg": "服务重启导致任务中断，可重新提交",
                    "error": {
                        "type": "TASK_INTERRUPTED",
                        "message": "服务重启导致任务中断",
                        "retryable": True,
                    },
                }
            )
            recovered = True
    for batch in restored_batches.values():
        upload_v2.cleanup_staging(upload_context(), batch)
        if batch.get("status") in {"queued", "running"}:
            batch["status"] = "failed"
            batch["failed"] = max(
                int(batch.get("failed", 0)),
                int(batch.get("total", 0))
                - int(batch.get("succeeded", 0)),
            )
            batch.setdefault("errors", []).append(
                {
                    "filename": "",
                    "reason": "SERVICE_RESTARTED",
                }
            )
            recovered = True

    ACTIVE_TASKS.clear()
    ACTIVE_TASKS.update(restored_tasks)
    ACTIVE_BATCHES.clear()
    ACTIVE_BATCHES.update(restored_batches)
    if recovered:
        persist_runtime_state()


def persist_session_state(*, strict: bool = False) -> None:
    with PERSISTENCE_SAVE_LOCK:
        try:
            save_session_state(SESSION_STATE_PATH, ACTIVE_SESSIONS, RESUME_SESSION_OWNERS)
            PERSISTENCE_FAILURES.discard("session")
        except Exception as error:
            PERSISTENCE_FAILURES.add("session")
            logger.error(f"[会话状态保存失败] error_type={type(error).__name__}")
            if strict:
                raise StatePersistenceError("状态存储不可用") from error


def retry_pending_state() -> None:
    if "runtime" in PERSISTENCE_FAILURES:
        persist_runtime_state()
    if "session" in PERSISTENCE_FAILURES:
        persist_session_state()


def _restore_session_state() -> None:
    try:
        sessions, resume_owners = load_session_state(SESSION_STATE_PATH)
    except Exception as error:
        logger.error(
            "[会话状态恢复失败] "
            f"error_type={type(error).__name__}"
        )
        return

    now = time.time()
    safe_sessions = {}
    for session_id, session in sessions.items():
        try:
            created_at = float(session.get("created_at", now))
            last_seen = float(session.get("last_seen", created_at))
            cleanup_after_raw = session.get("cleanup_after")
            cleanup_after = (
                float(cleanup_after_raw)
                if cleanup_after_raw is not None
                else None
            )
        except (TypeError, ValueError):
            continue
        safe_sessions[session_id] = {
            "created_at": created_at,
            "last_seen": last_seen,
            "cleanup_after": cleanup_after,
            "resume_metadata": session.get("resume_metadata", {}),
            "resetting": bool(session.get("resetting", False)),
            "closing": bool(session.get("closing", False)),
            "pool_generation": int(session.get("pool_generation", 0)),
        }

    ACTIVE_SESSIONS.clear()
    ACTIVE_SESSIONS.update(safe_sessions)
    RESUME_SESSION_OWNERS.clear()
    RESUME_SESSION_OWNERS.update(
        {
            resume_id: session_id
            for resume_id, session_id in resume_owners.items()
            if session_id in safe_sessions
        }
    )
    # A durable cleanup intent wins over an older runtime snapshot after a crash.
    pending_cleanup = {sid for sid, state in safe_sessions.items()
                       if state.get("resetting") or state.get("closing")}
    for records in (ACTIVE_TASKS, ACTIVE_BATCHES):
        for record_id, record in list(records.items()):
            if record.get("session_id") in pending_cleanup:
                records.pop(record_id, None)


def create_session_record() -> tuple[str, dict[str, Any]]:
    session_id = f"SESSION_{uuid.uuid4().hex.upper()}"
    now = time.time()
    session = {
        "created_at": now,
        "last_seen": now,
        "cleanup_after": None,
    }
    ACTIVE_SESSIONS[session_id] = session
    try:
        persist_session_state(strict=True)
    except Exception:
        ACTIVE_SESSIONS.pop(session_id, None)
        raise
    return session_id, session


def touch_session(session_id: str, *, persist: bool = False) -> bool:
    session = ACTIVE_SESSIONS.get(session_id)
    if session is None or session.get("closing"):
        return False
    cleanup_was_scheduled = session.get("cleanup_after") is not None
    session["last_seen"] = time.time()
    session["cleanup_after"] = None
    if persist or cleanup_was_scheduled:
        persist_session_state(strict=True)
    return True


def active_session_id(request: Request) -> str | None:
    session_id = (
        request.headers.get(SESSION_HEADER)
        or request.query_params.get("session_id")
        or ""
    ).strip()
    if not valid_session_id(session_id):
        return None
    if not touch_session(session_id):
        return None
    return session_id


def session_required_response(request: Request):
    return error_response(
        request=request,
        status_code=401,
        msg="当前页面会话不存在或已过期，请刷新页面",
        error_type="SESSION_REQUIRED",
        retryable=True,
    )


def session_owns_task(session_id: str, task: dict[str, Any] | None) -> bool:
    return task is not None and task.get("session_id") == session_id


def session_owns_batch(session_id: str, batch: dict[str, Any] | None) -> bool:
    return batch is not None and batch.get("session_id") == session_id


async def cleanup_session(session_id: str, *, keep_session: bool = False) -> bool:
    lock = SESSION_CLEANUP_LOCKS.setdefault(session_id, asyncio.Lock())
    async with lock:
        # A second poll may have waited while the first reset completed. Do not
        # restart cleanup and accidentally include a newly uploaded batch.
        if keep_session and not ACTIVE_SESSIONS.get(session_id, {}).get("resetting"):
            return True
        try:
            return await _cleanup_session_locked(session_id, keep_session=keep_session)
        finally:
            if session_id not in ACTIVE_SESSIONS and SESSION_CLEANUP_LOCKS.get(session_id) is lock:
                SESSION_CLEANUP_LOCKS.pop(session_id, None)


async def _cleanup_session_locked(session_id: str, *, keep_session: bool = False) -> bool:
    session = ACTIVE_SESSIONS.get(session_id)
    if session is None:
        return True

    if not keep_session:
        session["closing"] = True
    # Do not delete anything until recovery can see the cleanup intent.
    persist_session_state(strict=True)
    for task_id, task in list(ACTIVE_TASKS.items()):
        if task.get("session_id") == session_id and not task.get("is_done"):
            task["stop_requested"] = True
            queued = ACTIVE_PIPELINE_TASKS.get(task_id)
            if task.get("status") == "queued" and queued is not None:
                queued.cancel()
            job_id = task.get("active_resume_id")
            if job_id:
                await AIModelClient.cancel_inference(job_id)

    has_active_batch = any(
        batch.get("session_id") == session_id
        and batch.get("status") in {"queued", "running"}
        for batch in ACTIVE_BATCHES.values()
    )
    if has_active_batch:
        if not keep_session:
            session["cleanup_after"] = time.time() + SESSION_RELEASE_GRACE_SECONDS
        return False

    running_tasks = [
        running_task
        for task_id, running_task in ACTIVE_PIPELINE_TASKS.items()
        if ACTIVE_TASKS.get(task_id, {}).get("session_id") == session_id
    ]
    if running_tasks:
        # Mark stop intent, let the current HTTP inference finish before removing files.
        return False

    resume_ids = sorted(
        resume_id
        for resume_id, owner_id in RESUME_SESSION_OWNERS.items()
        if owner_id == session_id
    )
    source_snapshot = {
        resume_id: RESUME_SOURCE_FILENAMES.get(resume_id)
        for resume_id in resume_ids
    }
    hash_snapshot = {
        resume_id: RESUME_FILE_HASHES.get(resume_id)
        for resume_id in resume_ids
    }
    bypass_snapshot = {
        resume_id
        for resume_id in resume_ids
        if resume_id in OCR_BYPASS_RESUME_IDS
    }

    if keep_session and S1_ENGINE_LOCK.locked():
        return False
    file_cleanup_failed = False
    async with S1_ENGINE_LOCK:
        try:
            if hasattr(S1Engine.faiss_engine, "remove_documents"):
                S1Engine.faiss_engine.remove_documents(resume_ids)
            OCR_BYPASS_RESUME_IDS.difference_update(resume_ids)
            for resume_id in resume_ids:
                RESUME_SOURCE_FILENAMES.pop(resume_id, None)
                RESUME_FILE_HASHES.pop(resume_id, None)

            if hasattr(S1Engine.faiss_engine, "save_index"):
                S1Engine.faiss_engine.save_index(FAISS_INDEX_PATH)
            save_ocr_bypass_ids(
                OCR_BYPASS_PATH,
                OCR_BYPASS_RESUME_IDS,
            )
            save_source_filename_map(
                SOURCE_FILENAME_MAP_PATH,
                RESUME_SOURCE_FILENAMES,
                set(getattr(S1Engine.faiss_engine, "doc_ids", []))
                | OCR_BYPASS_RESUME_IDS,
            )
            save_resume_hashes(RESUME_HASH_PATH, RESUME_FILE_HASHES)
        except Exception as error:
            logger.error(
                f"[会话数据清理失败] session_id={session_id}, "
                f"error_type={type(error).__name__}"
            )
            if recall_snapshot_exists():
                try:
                    S1Engine.faiss_engine.load_index(FAISS_INDEX_PATH)
                except Exception:
                    pass
            OCR_BYPASS_RESUME_IDS.update(bypass_snapshot)
            for resume_id, source_filename in source_snapshot.items():
                if source_filename is not None:
                    RESUME_SOURCE_FILENAMES[resume_id] = source_filename
            for resume_id, digest in hash_snapshot.items():
                if digest is not None:
                    RESUME_FILE_HASHES[resume_id] = digest
            if not keep_session:
                session["cleanup_after"] = time.time() + SESSION_RELEASE_GRACE_SECONDS
            return False

        for resume_id in resume_ids:
            resume_path = os.path.join(RAW_RESUME_DIR, resume_id)
            try:
                os.remove(resume_path)
            except FileNotFoundError:
                pass
            except OSError as error:
                logger.warning(
                    f"[会话 PDF 清理失败] resume_id={resume_id}, "
                    f"error_type={type(error).__name__}"
                )
                file_cleanup_failed = True
                if source_snapshot.get(resume_id) is not None:
                    RESUME_SOURCE_FILENAMES[resume_id] = source_snapshot[resume_id]
                if hash_snapshot.get(resume_id) is not None:
                    RESUME_FILE_HASHES[resume_id] = hash_snapshot[resume_id]
                continue
            RESUME_SESSION_OWNERS.pop(resume_id, None)

    if file_cleanup_failed:
        if not keep_session:
            session["cleanup_after"] = time.time() + SESSION_RELEASE_GRACE_SECONDS
        persist_session_state()
        return False

    for task_id in [
        task_id
        for task_id, task in ACTIVE_TASKS.items()
        if task.get("session_id") == session_id
    ]:
        ACTIVE_TASKS.pop(task_id, None)
        ACTIVE_PIPELINE_TASKS.pop(task_id, None)
    for batch_id in [
        batch_id
        for batch_id, batch in ACTIVE_BATCHES.items()
        if batch.get("session_id") == session_id
    ]:
        upload_v2.cleanup_staging(upload_context(), ACTIVE_BATCHES[batch_id])
        ACTIVE_BATCHES.pop(batch_id, None)
    for pending_key in [
        pending_key
        for pending_key in PENDING_UPLOAD_HASHES
        if pending_key[0] == session_id
    ]:
        PENDING_UPLOAD_HASHES.pop(pending_key, None)
    for key in [key for key in EXTRACTION_CACHE if key[0] == session_id]:
        EXTRACTION_CACHE.pop(key, None)
    # Persist removal before publishing ready; failures keep the cleanup gate closed.
    persist_runtime_state(strict=True)
    pending_session = dict(session)
    if keep_session:
        created_at = session.get("created_at", time.time())
        cleanup_after = session.get("cleanup_after")
        generation = session.get("pool_generation", 0)
        session.clear()
        session.update(created_at=created_at, last_seen=time.time(), cleanup_after=cleanup_after,
                       resetting=False, pool_generation=generation)
    else:
        ACTIVE_SESSIONS.pop(session_id, None)
    try:
        persist_session_state(strict=True)
    except Exception:
        session.clear()
        session.update(pending_session)
        ACTIVE_SESSIONS[session_id] = session
        raise
    logger.info(f"[会话数据已清理] session_id={session_id}, retained={keep_session}")
    return True


async def session_cleanup_loop() -> None:
    while True:
        await asyncio.sleep(SESSION_CLEANUP_INTERVAL_SECONDS)
        await asyncio.to_thread(retry_pending_state)
        now = time.time()
        expired_session_ids = [
            session_id
            for session_id, session in list(ACTIVE_SESSIONS.items())
            if (
                (
                    session.get("cleanup_after") is not None
                    and float(session["cleanup_after"]) <= now
                )
                or now - float(session.get("last_seen", now))
                >= SESSION_TTL_SECONDS
            )
        ]
        for session_id in expired_session_ids:
            try:
                await cleanup_session(session_id)
            except Exception as error:
                logger.error(
                    f"[会话清理循环异常] session_id={session_id}, "
                    f"error_type={type(error).__name__}"
                )
                session = ACTIVE_SESSIONS.get(session_id)
                if session is not None:
                    session["cleanup_after"] = (
                        time.time() + SESSION_RELEASE_GRACE_SECONDS
                    )
        # Reset progresses independently of heartbeat/release deadlines.
        for session_id, session in list(ACTIVE_SESSIONS.items()):
            if session.get("resetting") and not session.get("closing"):
                try:
                    await cleanup_session(session_id, keep_session=True)
                except Exception as error:
                    logger.error(f"[批次重置清理失败] error_type={type(error).__name__}")


def _reconcile_resume_hashes(allowed_resume_ids: set[str]) -> None:
    try:
        restored_hashes = load_resume_hashes(
            RESUME_HASH_PATH,
            RAW_RESUME_DIR,
            allowed_resume_ids,
        )
    except Exception as error:
        logger.error(
            "[简历指纹恢复失败，将重新计算] "
            f"error_type={type(error).__name__}"
        )
        restored_hashes = {}

    changed = set(restored_hashes) != allowed_resume_ids
    for resume_id in sorted(allowed_resume_ids):
        if resume_id in restored_hashes:
            continue
        resume_path = os.path.join(RAW_RESUME_DIR, resume_id)
        try:
            restored_hashes[resume_id] = sha256_file(resume_path)
        except OSError as error:
            logger.warning(
                "[简历指纹计算失败] "
                f"resume_id={resume_id}, "
                f"error_type={type(error).__name__}"
            )

    RESUME_FILE_HASHES.clear()
    RESUME_FILE_HASHES.update(restored_hashes)
    if changed or not os.path.isfile(RESUME_HASH_PATH):
        save_resume_hashes(RESUME_HASH_PATH, RESUME_FILE_HASHES)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global SESSION_CLEANUP_TASK
    _restore_runtime_state()
    _restore_session_state()
    logger.info("🚀 [主网关] 正在装载 Stage 1 算力防火墙...")
    S1Engine.extractor = PDFExtractor()
    S1Engine.vectorizer = ResumeVectorizer()
    S1Engine.faiss_engine = FAISSEngine(dimension=512, use_gpu=True)

    index_loaded = False
    try:
        if hasattr(S1Engine.faiss_engine, 'load_index') and recall_snapshot_exists():
            S1Engine.faiss_engine.load_index(FAISS_INDEX_PATH)
            index_loaded = True
            logger.info("✅ [主网关] 已成功从本地磁盘恢复历史 FAISS 向量库！")
        else:
            logger.info("ℹ️  [主网关] 底层暂未实现持久化或无历史库，使用纯内存模式。")
    except Exception as e:
        logger.error(
            f"❌ [主网关] 恢复 FAISS 索引失败: "
            f"error_type={type(e).__name__}"
        )
        raise RuntimeError("历史召回索引恢复失败，已停止启动以保护候选池；请检查或恢复索引快照") from e

    try:
        OCR_BYPASS_RESUME_IDS.clear()
        OCR_BYPASS_RESUME_IDS.update(
            load_ocr_bypass_ids(OCR_BYPASS_PATH, RAW_RESUME_DIR)
        )
    except Exception as error:
        logger.error(
            "[主网关] 恢复 OCR 旁路清单失败: "
            f"error_type={type(error).__name__}"
        )

    allowed_resume_ids = set(
        getattr(S1Engine.faiss_engine, "doc_ids", [])
    ) | OCR_BYPASS_RESUME_IDS
    try:
        RESUME_SOURCE_FILENAMES.clear()
        RESUME_SOURCE_FILENAMES.update(
            load_source_filename_map(
                SOURCE_FILENAME_MAP_PATH,
                allowed_resume_ids,
            )
        )
    except Exception as error:
        logger.error(
            "[主网关] 恢复源文件名映射失败: "
            f"error_type={type(error).__name__}"
        )

    try:
        _reconcile_resume_hashes(allowed_resume_ids)
    except Exception as error:
        logger.error(
            "[主网关] 简历指纹初始化失败: "
            f"error_type={type(error).__name__}"
        )

    restored_owners = dict(RESUME_SESSION_OWNERS)
    RESUME_SESSION_OWNERS.clear()
    RESUME_SESSION_OWNERS.update(
        {
            resume_id: session_id
            for resume_id, session_id in restored_owners.items()
            if (
                (resume_id in allowed_resume_ids or (
                    os.path.basename(resume_id) == resume_id and
                    os.path.isfile(os.path.join(RAW_RESUME_DIR, resume_id))))
                and session_id in ACTIVE_SESSIONS
            )
        }
    )
    persist_session_state()

    logger.info(
        "✅ [主网关] 引擎就绪！"
        f" OCR旁路简历数量={len(OCR_BYPASS_RESUME_IDS)}"
    )
    SESSION_CLEANUP_TASK = asyncio.create_task(session_cleanup_loop())
    yield
    if SESSION_CLEANUP_TASK is not None:
        SESSION_CLEANUP_TASK.cancel()
        await asyncio.gather(
            SESSION_CLEANUP_TASK,
            return_exceptions=True,
        )
        SESSION_CLEANUP_TASK = None
    running_tasks = list(ACTIVE_PIPELINE_TASKS.values())
    for running_task in running_tasks:
        running_task.cancel()
    if running_tasks:
        await asyncio.gather(*running_tasks, return_exceptions=True)
    persist_runtime_state()
    logger.info("🛑 [主网关] 正在关闭...")

app = FastAPI(title="Nexus Core API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.add_middleware(upload_v2.UploadBodyLimitMiddleware)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request_id = ensure_request_id(request)
    session_id = request.headers.get(SESSION_HEADER, "")
    request.state.pool_generation = ACTIVE_SESSIONS.get(session_id, {}).get("pool_generation", 0)
    if (ACTIVE_SESSIONS.get(session_id, {}).get("resetting") and
        ((request.method == "POST" and (request.url.path == "/api/v1/database/upload" or
                                        request.url.path.startswith("/api/v1/task/"))) or
         (request.method == "DELETE" and request.url.path.startswith("/api/v1/database/resume/")))):
        response = session_resetting_response(request)
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    response = await call_next(request)
    if request.url.path.startswith("/api/v1/system/"):
        response.headers["Cache-Control"] = "no-store"
    response.headers[REQUEST_ID_HEADER] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    return validation_error_response(request, exc)


@app.exception_handler(StarletteHTTPException)
async def handle_http_error(request: Request, exc: StarletteHTTPException):
    return http_error_response(request, exc.status_code)


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception):
    request_id = ensure_request_id(request)
    logger.exception(
        f"❌ [网关未处理异常] request_id={request_id}, "
        f"error_type={type(exc).__name__}"
    )
    return error_response(
        request=request,
        status_code=500,
        msg="服务内部错误",
        error_type="INTERNAL_ERROR",
    )


@app.exception_handler(StatePersistenceError)
async def handle_storage_error(request: Request, exc: StatePersistenceError):
    return storage_unavailable_response(request)


@app.get("/api/v1/system/health")
async def get_system_health(request: Request):
    recall_ready = all(
        engine is not None
        for engine in (
            S1Engine.extractor,
            S1Engine.vectorizer,
            S1Engine.faiss_engine,
        )
    )
    services = dict(await collect_service_status(recall_ready))
    storage_failed = bool(PERSISTENCE_FAILURES)
    if storage_failed:
        services["gateway"] = "down"
    is_healthy = all(status == "up" for status in services.values())
    health_data = {
        "status": "ok" if is_healthy else "degraded",
        "services": services,
    }
    if not is_healthy:
        health_data["unavailable_services"] = [
            name for name, state in services.items() if state != "up"
        ]
        return error_response(
            request=request,
            status_code=503,
            msg="状态存储不可用" if storage_failed else "部分服务不可用",
            error_type="PERSISTENCE_UNAVAILABLE" if storage_failed else "MODEL_SERVICE_UNAVAILABLE",
            retryable=not storage_failed,
            data=health_data,
        )
    return api_response(
        request=request,
        status_code=200,
        msg="服务正常",
        data=health_data,
    )


@app.get("/api/v1/system/capabilities")
async def get_system_capabilities(request: Request):
    return api_response(
        request=request,
        status_code=200,
        msg="操作成功",
        data={
            **upload_v2.capabilities(upload_context()),
            "max_file_size_mb": upload_v2.Limits.configured(upload_context()).file_bytes / upload_v2.CHUNK,
            "max_files_per_batch": upload_v2.Limits.configured(upload_context()).files,
            "target_count_min": 1,
            "max_jd_utf8_bytes": MAX_JD_UTF8_BYTES,
            "target_count_max": 25,
            "task_timeout_seconds": TASK_TIMEOUT_SECONDS,
            "max_concurrent_tasks": MAX_CONCURRENT_TASKS,
            "max_queued_tasks": MAX_QUEUED_TASKS,
            "ocr_page_mode": OCR_PAGE_MODE,
            "session_ttl_seconds": SESSION_TTL_SECONDS,
            "session_reset_supported": True,
        },
    )


@app.post("/api/v1/session")
async def create_browser_session(request: Request):
    session_id, _ = create_session_record()
    return api_response(
        request=request,
        status_code=201,
        msg="临时会话已创建",
        data={
            "session_id": session_id,
            "expires_in_seconds": SESSION_TTL_SECONDS,
        },
    )


@app.post("/api/v1/session/{session_id}/heartbeat")
async def heartbeat_browser_session(session_id: str, request: Request):
    if not valid_session_id(session_id) or not touch_session(
        session_id,
        persist=True,
    ):
        return error_response(
            request=request,
            status_code=404,
            msg="临时会话不存在或已过期",
            error_type="SESSION_NOT_FOUND",
        )
    return api_response(
        request=request,
        status_code=200,
        msg="会话已续期",
        data={
            "session_id": session_id,
            "expires_in_seconds": SESSION_TTL_SECONDS,
        },
    )


@app.post("/api/v1/session/{session_id}/release")
async def release_browser_session(session_id: str, request: Request):
    session = ACTIVE_SESSIONS.get(session_id)
    if not valid_session_id(session_id) or session is None:
        return error_response(
            request=request,
            status_code=404,
            msg="临时会话不存在或已过期",
            error_type="SESSION_NOT_FOUND",
        )
    previous_deadline = session.get("cleanup_after")
    session["cleanup_after"] = (
        time.time() + SESSION_RELEASE_GRACE_SECONDS
    )
    try:
        persist_session_state(strict=True)
    except Exception:
        session["cleanup_after"] = previous_deadline
        raise
    return api_response(
        request=request,
        status_code=202,
        msg="会话清理已登记",
        data={
            "session_id": session_id,
            "cleanup_after_seconds": SESSION_RELEASE_GRACE_SECONDS,
        },
    )


def session_resetting_response(request: Request):
    return error_response(request=request, status_code=409, msg="正在清空本次简历，请等待完成",
                          error_type="SESSION_RESETTING", retryable=True)


def superseded_write_response(session_id: str, request: Request):
    current = ACTIVE_SESSIONS[session_id].get("pool_generation", 0)
    if getattr(request.state, "pool_generation", current) != current:
        return error_response(request=request, status_code=409, msg="旧批次请求已失效，请重新选择文件或提交新任务",
                              error_type="REQUEST_SUPERSEDED", retryable=False)
    return None


@app.post("/api/v1/session/{session_id}/reset")
async def reset_browser_session(session_id: str, request: Request):
    owner = active_session_id(request)
    if not owner:
        return session_required_response(request)
    if owner != session_id:
        return error_response(request=request, status_code=404, msg="临时会话不存在", error_type="SESSION_NOT_FOUND")
    session = ACTIVE_SESSIONS[session_id]
    if not session.get("resetting"):
        session["pool_generation"] = session.get("pool_generation", 0) + 1
    session["resetting"] = True
    try:
        ready = await cleanup_session(session_id, keep_session=True)
    except Exception as error:
        logger.error(f"[批次重置失败] error_type={type(error).__name__}")
        return error_response(request=request, status_code=503, msg="暂未完成清理，请继续查询",
                              error_type="SESSION_RESET_INCOMPLETE", retryable=True)
    return api_response(request=request, status_code=200 if ready else 202,
        msg="已清空，可以上传新一批简历" if ready else "正在等待当前处理安全结束",
        data={"session_id": session_id, "status": "ready" if ready else "resetting"})


@app.get("/api/v1/session/{session_id}/reset")
async def get_session_reset_status(session_id: str, request: Request):
    owner = active_session_id(request)
    if not owner:
        return session_required_response(request)
    if owner != session_id:
        return error_response(request=request, status_code=404, msg="临时会话不存在", error_type="SESSION_NOT_FOUND")
    return api_response(request=request, status_code=200, msg="清理状态已更新",
        data={"session_id": session_id,
              "status": "resetting" if ACTIVE_SESSIONS[session_id].get("resetting") else "ready"})


async def run_local_work(function, *args):
    worker = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Do not release shared state or inputs while a native worker still uses them.
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not worker.cancelled():
            worker.exception()
        raise


def query_recall(jd_text: str):
    jd_tensor = S1Engine.vectorizer.encode([jd_text])
    jd_vector_np = jd_tensor.cpu().numpy() if hasattr(jd_tensor, "cpu") else jd_tensor.numpy()
    return S1Engine.faiss_engine.search(
        jd_vector_np, top_k=max(25, len(getattr(S1Engine.faiss_engine, "doc_ids", []))))


async def extract_recalled_resume(filename: str) -> dict[str, Any]:
    owner = RESUME_SESSION_OWNERS.get(filename, "")
    key = (owner, RESUME_FILE_HASHES.get(filename, filename), EXTRACTION_CONFIG_VERSION)
    if key in EXTRACTION_CACHE:
        return dict(EXTRACTION_CACHE[key], resume_id=filename,
                    source_filename=RESUME_SOURCE_FILENAMES.get(filename, filename))
    pdf_path = os.path.join(RAW_RESUME_DIR, filename)
    native = await run_local_work(S1Engine.extractor.extract_text, pdf_path) if filename.lower().endswith(".pdf") else ""
    directory = tempfile.mkdtemp(prefix="resume-document-")
    retained = False
    try:
        image_path = os.path.join(directory, "document.png")
        await run_local_work(render_document, pdf_path, image_path)
        try:
            extraction = await AIModelClient.call_vision_service(image_path, job_id=filename)
        except AIModelServiceError as error:
            pending = getattr(error, "pending_inference", None)
            if pending is not None:
                AIModelClient.retain_inference_workspace(pending, directory)
                retained = True
            if not native.strip():
                raise
            extraction = S2ExtractionResult(parse_source=QWEN_FALLBACK_SOURCE, raw_text=native)
    finally:
        if not retained:
            shutil.rmtree(directory)
    if extraction.parsed_resume is None and not extraction.raw_text.strip():
        raise AIModelServiceError("未识别到有效简历内容", retryable=False)
    value = {"resume_id": filename, "source_filename": RESUME_SOURCE_FILENAMES.get(filename, filename),
             "raw_text": extraction.raw_text, "parsed_resume": extraction.parsed_resume,
             "parse_source": extraction.parse_source, "extraction_source": extraction.extraction_source}
    EXTRACTION_CACHE[key] = value
    return dict(value)


def require_task_active(task: dict) -> None:
    if task.get("stop_requested"):
        raise asyncio.CancelledError()


async def pipeline_worker(task_id: str, jd_text: str, target_count: int):
    task = ACTIVE_TASKS[task_id]
    session_id = str(task.get("session_id") or "")
    top_candidates = []
    update_task_record(task_id, status="running")
    
    try:
        require_task_active(task)
        snapshot = set(task.get("request", {}).get("resume_ids", RESUME_SESSION_OWNERS))
        # --- 漏斗 1: 极速召回 ---
        update_task_record(
            task_id,
            stage=1,
            progress=10,
            msg="FAISS 向量检索中...",
        )
        async with S1_ENGINE_LOCK:
            all_indexed_resume_ids = set(
                getattr(S1Engine.faiss_engine, "doc_ids", [])
            )
            indexed_resume_ids = (
                {
                    resume_id
                    for resume_id in all_indexed_resume_ids
                    if RESUME_SESSION_OWNERS.get(resume_id) == session_id and resume_id in snapshot
                }
                if session_id
                else all_indexed_resume_ids
            )
            if indexed_resume_ids:
                search_results = await run_local_work(query_recall, jd_text)
                if session_id:
                    search_results = [
                        result
                        for result in search_results
                        if RESUME_SESSION_OWNERS.get(
                            result.get("resume_id", "")
                        )
                        == session_id and result.get("resume_id") in snapshot
                    ][:25]
            else:
                search_results = []
            bypass_filenames = sorted(
                resume_id
                for resume_id in OCR_BYPASS_RESUME_IDS
                if (
                    resume_id in snapshot and os.path.isfile(os.path.join(RAW_RESUME_DIR, resume_id))
                    and (
                        not session_id
                        or RESUME_SESSION_OWNERS.get(resume_id)
                        == session_id
                    )
                )
            )

        recalled_filenames = [res["resume_id"] for res in search_results]
        selected_filenames = list(
            dict.fromkeys(recalled_filenames + bypass_filenames)
        )
        initial_resume_ids = indexed_resume_ids | set(bypass_filenames)
        update_task_record(
            task_id,
            pool_stats={
                "initial_count": len(initial_resume_ids),
                "survived_count": len(selected_filenames),
                "ocr_bypass_count": len(bypass_filenames),
                "text_recalled_count": len(recalled_filenames),
                "requested_count": target_count,
            },
        )
        
        if not selected_filenames:
            raise ValueError("候选简历池为空！请确认是否已入库简历。")
            
        update_task_record(task_id, progress=25)
        
        # --- 漏斗 2: 视觉提取 (处理多页长图) ---
        update_task_record(
            task_id,
            stage=2,
            progress=25,
            msg="DeepSeek-OCR 简历解析中...",
        )
        parsed_results = []
        candidate_failures = []
        for idx, filename in enumerate(selected_filenames):
            require_task_active(task)
            task["active_resume_id"] = filename
            source_filename = RESUME_SOURCE_FILENAMES.get(filename, filename)
            try:
                parsed_results.append(await extract_recalled_resume(filename))
            except Exception as error:
                logger.error(
                    f"[S2 候选人处理失败] idx={idx}, "
                    f"error_type={type(error).__name__}"
                )
                candidate_failures.append(
                    build_candidate_failure(
                        filename,
                        source_filename,
                        "ocr",
                        error,
                    )
                )
            finally:
                update_task_record(
                    task_id,
                    pool_stats={**task.get("pool_stats", {}), "ocr_completed_count":idx+1,
                                "processed_count":len(candidate_failures), "scored_count":0,
                                "failed_count":len(candidate_failures)},
                    progress=scaled_progress(
                        25,
                        45,
                        idx + 1,
                        len(selected_filenames),
                    ),
                )

        if not parsed_results:
            aggregate_error = aggregate_candidate_error(candidate_failures)
            update_task_record(
                task_id,
                candidate_summary={**task.get("pool_stats", {}), **candidate_summary(
                    len(selected_filenames),
                    0,
                    candidate_failures,
                ), "displayed_count":0},
                candidate_errors=candidate_failures,
            )
            raise AIModelServiceError(
                aggregate_error["message"],
                error_type=aggregate_error["type"],
                retryable=aggregate_error["retryable"],
            )

        # --- 漏斗 3: 逻辑精排 (直接 JSON 只评估，其他路径联合抽取) ---
        update_task_record(
            task_id,
            stage=3,
            progress=70,
            msg="Qwen-7B 结构校验与评估中...",
        )

        async def evaluate_one(item):
            require_task_active(task)
            s3_output = await AIModelClient.call_decision_service(
                jd_text,
                item["raw_text"],
                parsed_resume=item["parsed_resume"],
                job_id=item["resume_id"],
            )
            return item, s3_output

        # Qwen 只有一份模型实例。串行评估可避免多个 generate 同时抢占显存。
        for idx, item in enumerate(parsed_results):
            task["active_resume_id"] = item["resume_id"]
            try:
                result_item, s3_output = await evaluate_one(item)
            except Exception as error:
                logger.error(
                    f"[S3 请求失败] idx={idx}, "
                    f"error_type={type(error).__name__}"
                )
                candidate_failures.append(
                    build_candidate_failure(
                        item["resume_id"],
                        item["source_filename"],
                        "decision",
                        error,
                    )
                )
            else:
                try:
                    if not isinstance(s3_output, dict):
                        raise AIModelServiceError(
                            "决策模型响应不合法",
                            error_type="MODEL_INVALID_RESPONSE",
                            retryable=False,
                        )

                    ai_eval = s3_output.get("ai_evaluation", {})
                    parsed_res = result_item["parsed_resume"] or s3_output.get(
                        "parsed_resume",
                        {},
                    )

                    candidate = CandidateData(
                        resume_id=result_item["resume_id"],
                        source_filename=result_item["source_filename"],
                        **upload_v2.metadata(upload_context(), result_item["resume_id"]),
                        parse_source=result_item["parse_source"],
                        ai_evaluation=ai_eval,
                        parsed_resume=parsed_res,
                        scoring_source=s3_output.get("scoring_source", "lora"),
                        extraction_source=(s3_output.get("extraction_source", "qwen_fallback") if result_item["parsed_resume"] is None
                                           else result_item.get("extraction_source", "v3")),
                        fallback_reason=s3_output.get("fallback_reason", ""),
                    )
                    top_candidates.append(candidate.model_dump())
                    if s3_output.get("extraction_source") == "base_json_recovery":
                        key = (session_id, RESUME_FILE_HASHES.get(item["resume_id"], item["resume_id"]), EXTRACTION_CONFIG_VERSION)
                        EXTRACTION_CACHE[key] = dict(result_item, parsed_resume=parsed_res,
                            parse_source=QWEN_FALLBACK_SOURCE, extraction_source="base_json_recovery")
                except Exception as error:
                    logger.error(
                        f"[S3 候选人结果失败] idx={idx}, "
                        f"error_type={type(error).__name__}"
                    )
                    candidate_failures.append(
                        build_candidate_failure(
                            item["resume_id"],
                            item["source_filename"],
                            "decision",
                            error,
                        )
                    )
            update_task_record(
                task_id,
                pool_stats={**task.get("pool_stats", {}), "processed_count":len(top_candidates)+len(candidate_failures),
                            "scored_count":len(top_candidates), "failed_count":len(candidate_failures)},
                progress=scaled_progress(
                    70,
                    29,
                    idx + 1,
                    len(parsed_results),
                ),
            )

        if not top_candidates:
            aggregate_error = aggregate_candidate_error(candidate_failures)
            update_task_record(
                task_id,
                candidate_summary={**task.get("pool_stats", {}), **candidate_summary(
                    len(selected_filenames),
                    0,
                    candidate_failures,
                ), "displayed_count":0},
                candidate_errors=candidate_failures,
            )
            raise AIModelServiceError(
                aggregate_error["message"],
                error_type=aggregate_error["type"],
                retryable=aggregate_error["retryable"],
            )

        # --- 收尾 ---
        require_task_active(task)
        top_candidates.sort(key=candidate_sort_key)
        previous_key = None
        rank = 0
        for position, candidate in enumerate(top_candidates, 1):
            key = candidate_sort_key(candidate)[:-1]
            if key != previous_key:
                rank = position
            candidate["rank"] = rank
            previous_key = key
        summary = candidate_summary(
            len(selected_filenames),
            len(top_candidates),
            candidate_failures,
        )
        summary.update(task.get("pool_stats", {}))
        summary.update(processed_count=len(selected_filenames), scored_count=len(top_candidates),
                       failed_count=len(candidate_failures), requested_count=target_count,
                       displayed_count=min(target_count, len(top_candidates)))
        update_task_record(
            task_id,
            status="succeeded",
            stage=4,
            is_done=True,
            results=top_candidates[:target_count],
            msg=(
                "评估完成"
                if not candidate_failures
                else "评估完成，部分候选人处理失败"
            ),
            progress=100,
            error=None,
            candidate_summary=summary,
            candidate_errors=candidate_failures,
        )

    except StatePersistenceError:
        # update_task_record has already published an explicit failed in-memory state.
        pass
    except AIModelServiceError as e:
        logger.error(
            f"❌ [流水线模型服务异常] error_type={e.error_type}"
        )
        update_task_record(
            task_id,
            status="failed",
            is_done=True,
            msg=str(e),
            error={
                "type": e.error_type,
                "message": str(e),
                "retryable": e.retryable,
            },
        )
    except Exception as e:
        logger.error(f"❌ [流水线异常] error_type={type(e).__name__}")
        update_task_record(
            task_id,
            status="failed",
            is_done=True,
            msg="任务处理失败",
            error={
                "type": "INTERNAL_ERROR",
                "message": "任务处理失败",
                "retryable": False,
            },
        )
    finally:
        persist_runtime_state()
        logger.info(f"🧹 [{task_id}] 流水线结束，触发 V100 显存清理...")
        VRAMMonitor.check_and_clean(threshold_mb=28000)


def task_capacity_reached() -> bool:
    active_count = sum(
        1
        for task in ACTIVE_TASKS.values()
        if task.get("status") in {"queued", "running"}
    )
    return active_count >= MAX_CONCURRENT_TASKS + MAX_QUEUED_TASKS


async def run_pipeline_controlled(
    task_id: str,
    jd_text: str,
    target_count: int,
) -> None:
    current_task = asyncio.current_task()
    if current_task is not None:
        ACTIVE_PIPELINE_TASKS[task_id] = current_task

    try:
        async with TASK_EXECUTION_SEMAPHORE:
            task = ACTIVE_TASKS.get(task_id)
            if task is None or task.get("is_done"):
                return
            if TASK_TIMEOUT_SECONDS > 0:
                worker = asyncio.create_task(pipeline_worker(task_id, jd_text, target_count))
                try:
                    await asyncio.wait_for(asyncio.shield(worker), timeout=TASK_TIMEOUT_SECONDS)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    task["stop_requested"] = True
                    await asyncio.gather(worker, return_exceptions=True)
                    raise
            else:
                await pipeline_worker(task_id, jd_text, target_count)
    except StatePersistenceError:
        logger.error(f"[任务状态存储失败] task_id={task_id}")
    except asyncio.TimeoutError:
        logger.error(f"[任务总超时] task_id={task_id}")
        update_task_record(
            task_id,
            status="failed",
            is_done=True,
            msg="任务处理超时",
            error={
                "type": "MODEL_TIMEOUT",
                "message": "任务处理超过总时限",
                "retryable": True,
            },
        )
    except asyncio.CancelledError:
        logger.info(f"[任务已取消] task_id={task_id}")
        update_task_record(
            task_id,
            status="cancelled",
            is_done=True,
            msg="任务已取消",
            error={
                "type": "TASK_CANCELLED",
                "message": "任务已由用户取消",
                "retryable": False,
            },
        )
    finally:
        if ACTIVE_PIPELINE_TASKS.get(task_id) is current_task:
            ACTIVE_PIPELINE_TASKS.pop(task_id, None)
        persist_runtime_state()
        VRAMMonitor.check_and_clean(threshold_mb=28000)


def create_task_record(
    jd_text: str,
    target_count: int,
    retry_of: str | None = None,
    session_id: str = "",
) -> tuple[str, dict[str, Any]]:
    task_id = f"TASK_{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    task = {
        "status": "queued",
        "stage": 0,
        "progress": 0,
        "is_done": False,
        "results": [],
        "msg": "初始化",
        "error": None,
        "created_at": created_at,
        "retry_of": retry_of,
        "session_id": session_id,
        "event_sequence": 0,
        "request": {
            "jd_text": jd_text,
            "target_count": target_count,
            "resume_ids": [rid for rid, owner in RESUME_SESSION_OWNERS.items() if owner == session_id],
        },
    }
    ACTIVE_TASKS[task_id] = task
    try:
        persist_runtime_state(strict=True)
    except Exception:
        ACTIVE_TASKS.pop(task_id, None)
        raise
    return task_id, task

@app.get("/api/v1/resume/{resume_id}/pdf")
async def view_original_pdf(resume_id: str, request: Request):
    if not resume_id.lower().endswith(".pdf"):
        raise HTTPException(404, "该简历不是PDF")
    return await view_original_document(resume_id, request)


@app.get("/api/v1/resume/{resume_id}/original")
async def view_original_document(resume_id: str, request: Request):
    session_id = active_session_id(request)
    if not session_id or RESUME_SESSION_OWNERS.get(resume_id) != session_id:
        raise HTTPException(404, "当前会话中不存在该简历")
    path = os.path.join(RAW_RESUME_DIR, os.path.basename(resume_id))
    if not os.path.isfile(path):
        raise HTTPException(404, "简历已过期")
    meta = upload_v2.metadata(upload_context(), resume_id)
    return FileResponse(path, media_type=meta["media_type"],
        filename=RESUME_SOURCE_FILENAMES.get(resume_id, resume_id),
        content_disposition_type="inline", headers={"Cache-Control":"no-store", "X-Content-Type-Options":"nosniff"})


@app.post("/api/v1/task/submit")
async def submit_task(
    req: TaskSubmitRequest,
    background_tasks: BackgroundTasks,
    request: Request,
):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    if PERSISTENCE_FAILURES:
        return storage_unavailable_response(request)
    if ACTIVE_SESSIONS[session_id].get("resetting"):
        return session_resetting_response(request)
    superseded = superseded_write_response(session_id, request)
    if superseded is not None:
        return superseded
    if any(b.get("session_id") == session_id and b.get("status") in {"queued", "running"}
           for b in ACTIVE_BATCHES.values()):
        return error_response(request=request, status_code=409, msg="简历仍在检查或入库中",
                              error_type="UPLOAD_BATCH_RUNNING")
    if any(t.get("session_id") == session_id and t.get("status") in {"queued", "running"}
           for t in ACTIVE_TASKS.values()):
        return error_response(request=request, status_code=409, msg="当前会话已有运行中的任务",
                              error_type="TASK_ALREADY_RUNNING")
    if task_capacity_reached():
        return error_response(
            request=request,
            status_code=429,
            msg="任务队列已满，请稍后重试",
            error_type="TASK_QUEUE_FULL",
            retryable=True,
        )
    task_id, task = create_task_record(
        req.jd_text,
        req.target_count,
        session_id=session_id,
    )
    background_tasks.add_task(
        run_pipeline_controlled,
        task_id,
        req.jd_text,
        req.target_count,
    )
    return api_response(
        request=request,
        status_code=202,
        msg="任务已创建",
        data={
            "task_id": task_id,
            "status": "queued",
            "created_at": task["created_at"],
        },
    )


@app.post("/api/v1/task/retry/{task_id}")
async def retry_task(
    task_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    if PERSISTENCE_FAILURES:
        return storage_unavailable_response(request)
    if ACTIVE_SESSIONS[session_id].get("resetting"):
        return session_resetting_response(request)
    superseded = superseded_write_response(session_id, request)
    if superseded is not None:
        return superseded
    if any(b.get("session_id") == session_id and b.get("status") in {"queued", "running"}
           for b in ACTIVE_BATCHES.values()):
        return error_response(request=request, status_code=409, msg="简历仍在检查或入库中",
                              error_type="UPLOAD_BATCH_RUNNING")
    if any(t.get("session_id") == session_id and t.get("status") in {"queued", "running"}
           for t in ACTIVE_TASKS.values()):
        return error_response(request=request, status_code=409, msg="当前会话已有运行中的任务",
                              error_type="TASK_ALREADY_RUNNING")
    source_task = ACTIVE_TASKS.get(task_id)
    if not session_owns_task(session_id, source_task):
        return error_response(
            request=request,
            status_code=404,
            msg="任务不存在",
            error_type="TASK_NOT_FOUND",
        )

    source_error = source_task.get("error") or {}
    if source_task.get("status") != "failed" or not source_error.get("retryable"):
        return error_response(
            request=request,
            status_code=409,
            msg="当前任务不可重试",
            error_type="TASK_NOT_RETRYABLE",
        )

    source_request = source_task.get("request") or {}
    jd_text = source_request.get("jd_text")
    target_count = source_request.get("target_count")
    if not isinstance(jd_text, str) or not isinstance(target_count, int):
        return error_response(
            request=request,
            status_code=409,
            msg="原任务缺少可重试参数",
            error_type="TASK_NOT_RETRYABLE",
        )

    if task_capacity_reached():
        return error_response(
            request=request,
            status_code=429,
            msg="任务队列已满，请稍后重试",
            error_type="TASK_QUEUE_FULL",
            retryable=True,
        )
    new_task_id, new_task = create_task_record(
        jd_text,
        target_count,
        retry_of=task_id,
        session_id=session_id,
    )
    background_tasks.add_task(
        run_pipeline_controlled,
        new_task_id,
        jd_text,
        target_count,
    )
    return api_response(
        request=request,
        status_code=202,
        msg="已创建重试任务",
        data={
            "task_id": new_task_id,
            "retry_of": task_id,
            "status": "queued",
            "created_at": new_task["created_at"],
        },
    )


@app.post("/api/v1/task/{task_id}/cancel")
async def cancel_task(task_id: str, request: Request):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    task = ACTIVE_TASKS.get(task_id)
    if not session_owns_task(session_id, task):
        return error_response(
            request=request,
            status_code=404,
            msg="任务不存在",
            error_type="TASK_NOT_FOUND",
        )
    if task.get("is_done"):
        return error_response(
            request=request,
            status_code=409,
            msg="任务已经结束，无法取消",
            error_type="TASK_ALREADY_FINISHED",
        )

    running_task = ACTIVE_PIPELINE_TASKS.get(task_id)
    if running_task is not None:
        running_task.cancel()
    else:
        update_task_record(
            task_id,
            status="cancelled",
            is_done=True,
            msg="任务已取消",
            error={
                "type": "TASK_CANCELLED",
                "message": "任务已由用户取消",
                "retryable": False,
            },
        )
    return api_response(
        request=request,
        status_code=202,
        msg="取消请求已接收",
        data={
            "task_id": task_id,
            "status": "cancelling" if running_task is not None else "cancelled",
        },
    )


@app.get("/api/v1/task/stream/{task_id}")
async def stream_task_progress(task_id: str, request: Request):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    task = ACTIVE_TASKS.get(task_id)
    if not session_owns_task(session_id, task):
        raise HTTPException(status_code=404, detail="任务不存在")

    async def event_generator():
        task = ACTIVE_TASKS[task_id]
        last_signature = None
        last_event_at = time.monotonic()
        while not task.get("is_done", False):
            if await request.is_disconnected():
                return

            signature = (
                task.get("status"),
                task.get("stage"),
                task.get("progress"),
                task.get("msg"),
            )
            now = time.monotonic()
            if signature != last_signature:
                yield build_progress_event(
                    task_id,
                    task,
                    event_id=next_event_id(task),
                )
                last_signature = signature
                last_event_at = now
            elif now - last_event_at >= SSE_HEARTBEAT_SECONDS:
                timestamp = datetime.now(timezone.utc).isoformat().replace(
                    "+00:00",
                    "Z",
                )
                yield build_heartbeat_event(
                    task_id,
                    timestamp,
                    event_id=next_event_id(task),
                )
                last_event_at = now
            await asyncio.sleep(SSE_POLL_SECONDS)

        if not await request.is_disconnected():
            yield build_terminal_event(
                task_id,
                task,
                event_id=next_event_id(task),
            )
        
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@app.get("/api/v1/task/result/{task_id}")
async def get_task_result(task_id: str, request: Request):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    task = ACTIVE_TASKS.get(task_id)
    if not session_owns_task(session_id, task):
        return error_response(
            request=request,
            status_code=404,
            msg="任务不存在",
            error_type="TASK_NOT_FOUND",
        )
    if PERSISTENCE_FAILURES:
        return storage_unavailable_response(request)
    if task.get("status") in {"failed", "cancelled"}:
        task_error = task.get("error") or {}
        error_type = task_error.get("type", "INTERNAL_ERROR")
        status_code = {
            "MODEL_TIMEOUT": 504,
            "MODEL_SERVICE_UNAVAILABLE": 503,
            "TASK_INTERRUPTED": 503,
            "TASK_CANCELLED": 409,
            "PERSISTENCE_UNAVAILABLE": 503,
        }.get(error_type, 500)
        return error_response(
            request=request,
            status_code=status_code,
            msg=task_error.get("message", "任务失败"),
            error_type=error_type,
            retryable=bool(task_error.get("retryable", False)),
        )
    if task.get("status") != "succeeded":
        return error_response(
            request=request,
            status_code=409,
            msg="任务未完成",
            error_type="TASK_NOT_READY",
        )
    await run_local_work(lambda: persist_runtime_state(strict=True))
    if PERSISTENCE_FAILURES:
        return storage_unavailable_response(request)
    return api_response(
        request=request,
        status_code=200,
        msg="评估完成",
        data={
            "task_id": task_id,
            "status": "succeeded",
            "top_candidates": task["results"],
            "summary": task.get("candidate_summary")
            or candidate_summary(0, len(task["results"]), []),
            "errors": task.get("candidate_errors", []),
        },
    )


@app.get("/api/v1/task/{task_id}")
async def get_task_status(task_id: str, request: Request):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    task = ACTIVE_TASKS.get(task_id)
    if not session_owns_task(session_id, task):
        return error_response(
            request=request,
            status_code=404,
            msg="任务不存在",
            error_type="TASK_NOT_FOUND",
        )

    data = {
        "task_id": task_id,
        "status": task.get("status", "queued"),
        "stage": stage_name(task.get("stage", 0)),
        "progress": task.get("progress", 0),
        "msg": task.get("msg", ""),
    }
    if task.get("retry_of"):
        data["retry_of"] = task["retry_of"]
    if task.get("status") in {"failed", "cancelled"}:
        data["error"] = task.get("error")
    if task.get("candidate_summary") is not None:
        data["summary"] = task["candidate_summary"]
        data["errors"] = task.get("candidate_errors", [])
    if task.get("pool_stats") is not None:
        data["pool_stats"] = task["pool_stats"]
    return api_response(
        request=request,
        status_code=200,
        msg="操作成功",
        data=data,
    )

def _process_upload_batch_sync(batch_id: str, saved_uploads: list[Any]):
    batch = ACTIVE_BATCHES[batch_id]
    batch["status"] = "running"
    persist_runtime_state()
    text_uploads = []
    bypass_uploads = []
    failed_uploads = []
    errors = []

    for saved_upload in saved_uploads:
        if batch.get("upload_contract_version") == 2 and any(ACTIVE_SESSIONS.get(batch["session_id"], {}).get(key) for key in ("closing", "resetting")):
            raise UploadValidationError("SESSION_EXPIRED")
        try:
            text = (S1Engine.extractor.extract_text(saved_upload.path)
                    if saved_upload.internal_filename.lower().endswith(".pdf") else "")
        except Exception as e:
            logger.error(
                f"❌ [入库文本提取失败] batch_id={batch_id}, "
                f"error_type={type(e).__name__}"
            )
            failed_uploads.append(saved_upload)
            errors.append(
                {
                    "filename": saved_upload.source_filename,
                    "reason": "PDF_EXTRACTION_FAILED",
                }
            )
            continue

        if text and len(text) > 20:
            text_uploads.append((saved_upload, text))
        else:
            bypass_uploads.append(saved_upload)

    successful_uploads = list(bypass_uploads)
    new_bypass_ids = {
        saved_upload.internal_filename
        for saved_upload in bypass_uploads
    }
    if bypass_uploads:
        OCR_BYPASS_RESUME_IDS.update(new_bypass_ids)

    indexed_uploads = []
    if text_uploads:
        if batch.get("upload_contract_version") == 2 and any(ACTIVE_SESSIONS.get(batch["session_id"], {}).get(key) for key in ("closing", "resetting")):
            raise UploadValidationError("SESSION_EXPIRED")
        texts = [text for _, text in text_uploads]
        doc_ids = [
            saved_upload.internal_filename
            for saved_upload, _ in text_uploads
        ]
        try:
            vectors_np, expanded_doc_ids = S1Engine.vectorizer.encode_resumes(
                texts,
                doc_ids,
            )
            if vectors_np is None:
                raise RuntimeError("向量化未返回结果")
            S1Engine.faiss_engine.build_index(vectors_np, expanded_doc_ids)
            indexed_uploads = [
                saved_upload
                for saved_upload, _ in text_uploads
            ]
            successful_uploads.extend(indexed_uploads)
        except Exception as error:
            logger.error(
                f"❌ [入库向量化失败] batch_id={batch_id}, "
                f"error_type={type(error).__name__}"
            )
            if hasattr(S1Engine.faiss_engine, "remove_documents"):
                try:
                    S1Engine.faiss_engine.remove_documents(doc_ids)
                except Exception as rollback_error:
                    logger.error(
                        f"❌ [入库向量回滚失败] batch_id={batch_id}, "
                        f"error_type={type(rollback_error).__name__}"
                    )
            failed_uploads.extend(
                saved_upload
                for saved_upload, _ in text_uploads
            )
            errors.extend(
                {
                    "filename": filename,
                    "reason": "INDEXING_FAILED",
                }
                for filename in (
                    saved_upload.source_filename
                    for saved_upload, _ in text_uploads
                )
            )

    for saved_upload in successful_uploads:
        digest = getattr(saved_upload, "sha256", "")
        if isinstance(digest, str) and len(digest) == 64:
            RESUME_FILE_HASHES[saved_upload.internal_filename] = digest

    try:
        if successful_uploads:
            save_ocr_bypass_ids(OCR_BYPASS_PATH, OCR_BYPASS_RESUME_IDS)
            if hasattr(S1Engine.faiss_engine, "save_index"):
                S1Engine.faiss_engine.save_index(FAISS_INDEX_PATH)
            allowed_resume_ids = set(
                getattr(S1Engine.faiss_engine, "doc_ids", [])
            ) | OCR_BYPASS_RESUME_IDS
            save_source_filename_map(
                SOURCE_FILENAME_MAP_PATH,
                RESUME_SOURCE_FILENAMES,
                allowed_resume_ids,
            )
            save_resume_hashes(RESUME_HASH_PATH, RESUME_FILE_HASHES)
            persist_session_state()
    except Exception as error:
        logger.error(
            f"❌ [入库元数据保存失败] batch_id={batch_id}, "
            f"error_type={type(error).__name__}"
        )
        rollback_ids = [
            saved_upload.internal_filename
            for saved_upload in successful_uploads
        ]
        OCR_BYPASS_RESUME_IDS.difference_update(rollback_ids)
        if hasattr(S1Engine.faiss_engine, "remove_documents"):
            S1Engine.faiss_engine.remove_documents(rollback_ids)
        for resume_id in rollback_ids:
            RESUME_SOURCE_FILENAMES.pop(resume_id, None)
            RESUME_FILE_HASHES.pop(resume_id, None)
            RESUME_SESSION_OWNERS.pop(resume_id, None)
        failed_uploads.extend(successful_uploads)
        errors.extend(
            {
                "filename": saved_upload.source_filename,
                "reason": "METADATA_PERSIST_FAILED",
            }
            for saved_upload in successful_uploads
        )
        successful_uploads = []
        try:
            save_ocr_bypass_ids(OCR_BYPASS_PATH, OCR_BYPASS_RESUME_IDS)
            if hasattr(S1Engine.faiss_engine, "save_index"):
                S1Engine.faiss_engine.save_index(FAISS_INDEX_PATH)
            save_source_filename_map(
                SOURCE_FILENAME_MAP_PATH,
                RESUME_SOURCE_FILENAMES,
                set(getattr(S1Engine.faiss_engine, "doc_ids", []))
                | OCR_BYPASS_RESUME_IDS,
            )
            save_resume_hashes(RESUME_HASH_PATH, RESUME_FILE_HASHES)
            persist_session_state()
        except Exception as rollback_error:
            logger.error(
                f"❌ [入库回滚保存失败] batch_id={batch_id}, "
                f"error_type={type(rollback_error).__name__}"
            )

    unique_failed_uploads = list({
        saved_upload.internal_filename: saved_upload
        for saved_upload in failed_uploads
    }.values())
    for saved_upload in unique_failed_uploads:
        resume_id = saved_upload.internal_filename
        OCR_BYPASS_RESUME_IDS.discard(resume_id)
        RESUME_SOURCE_FILENAMES.pop(resume_id, None)
        RESUME_FILE_HASHES.pop(resume_id, None)
        try:
            os.remove(saved_upload.path)
        except FileNotFoundError:
            pass
        except OSError as error:
            logger.warning(
                f"[失败文件清理失败] batch_id={batch_id}, "
                f"error_type={type(error).__name__}"
            )
            continue
        RESUME_SESSION_OWNERS.pop(resume_id, None)

    succeeded_count = len(successful_uploads)
    failed_count = len(unique_failed_uploads)
    batch.update(
        {
            "status": ("running" if batch.get("upload_contract_version") == 2
                       else "succeeded" if succeeded_count > 0 else "failed"),
            "processed": succeeded_count + failed_count,
            "succeeded": succeeded_count,
            "failed": failed_count,
            "bypassed": sum(
                1
                for saved_upload in successful_uploads
                if saved_upload.internal_filename in new_bypass_ids
            ),
            "errors": errors,
        }
    )
    persist_runtime_state()
    persist_session_state()


def _cleanup_unexpected_upload_batch(
    batch_id: str,
    saved_uploads: list[Any],
) -> None:
    resume_ids = [
        saved_upload.internal_filename
        for saved_upload in saved_uploads
    ]
    try:
        if hasattr(S1Engine.faiss_engine, "remove_documents"):
            S1Engine.faiss_engine.remove_documents(resume_ids)
        OCR_BYPASS_RESUME_IDS.difference_update(resume_ids)
        for resume_id in resume_ids:
            RESUME_SOURCE_FILENAMES.pop(resume_id, None)
            RESUME_FILE_HASHES.pop(resume_id, None)

        save_ocr_bypass_ids(OCR_BYPASS_PATH, OCR_BYPASS_RESUME_IDS)
        if hasattr(S1Engine.faiss_engine, "save_index"):
            S1Engine.faiss_engine.save_index(FAISS_INDEX_PATH)
        save_source_filename_map(
            SOURCE_FILENAME_MAP_PATH,
            RESUME_SOURCE_FILENAMES,
            set(getattr(S1Engine.faiss_engine, "doc_ids", []))
            | OCR_BYPASS_RESUME_IDS,
        )
        save_resume_hashes(RESUME_HASH_PATH, RESUME_FILE_HASHES)
        persist_session_state()
    except Exception as cleanup_error:
        logger.error(
            f"❌ [异常批次元数据清理失败] batch_id={batch_id}, "
            f"error_type={type(cleanup_error).__name__}"
        )

    for saved_upload in saved_uploads:
        try:
            os.remove(saved_upload.path)
        except FileNotFoundError:
            pass
        except OSError as cleanup_error:
            logger.warning(
                f"[异常批次文件清理失败] batch_id={batch_id}, "
                f"error_type={type(cleanup_error).__name__}"
            )
            continue
        RESUME_SESSION_OWNERS.pop(saved_upload.internal_filename, None)
    persist_session_state()

    batch = ACTIVE_BATCHES.get(batch_id)
    if batch is not None and batch.get("status") != "succeeded":
        batch.update(
            {
                "status": "failed",
                "processed": len(saved_uploads),
                "succeeded": 0,
                "failed": len(saved_uploads),
                "bypassed": 0,
                "errors": [
                    {
                        "filename": saved_upload.source_filename,
                        "reason": "BATCH_PROCESSING_FAILED",
                    }
                    for saved_upload in saved_uploads
                ],
            }
        )
        persist_runtime_state()


async def process_upload_batch(batch_id: str, saved_uploads: list[Any]):
    try:
        async with S1_ENGINE_LOCK:
            await asyncio.to_thread(
                _process_upload_batch_sync,
                batch_id,
                saved_uploads,
            )
    except Exception as error:
        logger.error(
            f"❌ [入库批处理异常] batch_id={batch_id}, "
            f"error_type={type(error).__name__}"
        )
        async with S1_ENGINE_LOCK:
            await asyncio.to_thread(
                _cleanup_unexpected_upload_batch,
                batch_id,
                saved_uploads,
            )
    finally:
        batch = ACTIVE_BATCHES.get(batch_id, {})
        session_id = str(batch.get("session_id") or "")
        async with UPLOAD_STATE_LOCK:
            for saved_upload in saved_uploads:
                digest = getattr(saved_upload, "sha256", "")
                pending_key = (session_id, digest)
                if PENDING_UPLOAD_HASHES.get(pending_key) == (
                    saved_upload.internal_filename
                ):
                    PENDING_UPLOAD_HASHES.pop(pending_key, None)


@app.get("/api/v1/database/upload-request/{request_id}")
async def get_upload_request_status(request_id: str, request: Request):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    if not upload_v2.valid_request_id(request_id):
        return error_response(request=request, status_code=422,
            msg="上传请求编号不合法", error_type="INVALID_UPLOAD_REQUEST_ID")
    for batch_id, batch in ACTIVE_BATCHES.items():
        if session_owns_batch(session_id, batch) and batch.get("upload_request_id") == request_id:
            return await get_batch_status(batch_id, request)
    return error_response(request=request, status_code=404,
        msg="尚未找到本会话上传请求记录，请稍后查询；这不表示服务器未接收文件",
        error_type="UPLOAD_REQUEST_NOT_FOUND")


@app.get("/api/v1/database/batch/{batch_id}")
async def get_batch_status(batch_id: str, request: Request):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    batch = ACTIVE_BATCHES.get(batch_id)
    if not session_owns_batch(session_id, batch):
        return error_response(
            request=request,
            status_code=404,
            msg="入库批次不存在",
            error_type="BATCH_NOT_FOUND",
        )
    if PERSISTENCE_FAILURES:
        return storage_unavailable_response(request)
    if batch.get("status") == "succeeded":
        await run_local_work(lambda: persist_runtime_state(strict=True))
    if PERSISTENCE_FAILURES:
        return storage_unavailable_response(request)
    return api_response(
        request=request,
        status_code=200,
        msg="操作成功",
        data={
            "batch_id": batch_id,
            **{key: batch[key] for key in ("phase", "total_is_final", "discovered_count", "accepted_count",
                "rejected_count", "duplicate_count", "rejected", "duplicates", "items", "archive_results", "ignored_count") if key in batch},
            "status": batch["status"],
            "total": batch["total"],
            "processed": batch["processed"],
            "succeeded": batch["succeeded"],
            "failed": batch["failed"],
            "bypassed": batch.get("bypassed", 0),
            "errors": batch["errors"],
        },
    )


@app.get("/api/v1/database/resumes")
async def list_database_resumes(request: Request):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    async with S1_ENGINE_LOCK:
        resume_ids = sorted(
            resume_id
            for resume_id in (
                set(getattr(S1Engine.faiss_engine, "doc_ids", []))
                | OCR_BYPASS_RESUME_IDS
            )
            if RESUME_SESSION_OWNERS.get(resume_id) == session_id
        )
        resumes = []
        for resume_id in resume_ids:
            resume_path = os.path.join(RAW_RESUME_DIR, resume_id)
            if not os.path.isfile(resume_path):
                continue
            resumes.append(
                {
                    "resume_id": resume_id,
                    "source_filename": RESUME_SOURCE_FILENAMES.get(
                        resume_id,
                        resume_id,
                    ),
                    "size_bytes": os.path.getsize(resume_path),
                    **upload_v2.metadata(upload_context(), resume_id),
                    "recall_mode": (
                        "ocr_bypass"
                        if resume_id in OCR_BYPASS_RESUME_IDS
                        else "faiss"
                    ),
                }
            )
    return api_response(
        request=request,
        status_code=200,
        msg="操作成功",
        data={
            "total": len(resumes),
            "resumes": resumes,
        },
    )


@app.delete("/api/v1/database/resume/{resume_id}")
async def delete_database_resume(resume_id: str, request: Request):
    session_id = active_session_id(request)
    if session_id is None:
        return session_required_response(request)
    if (
        os.path.basename(resume_id) != resume_id
        or not resume_id.startswith("RESUME_")
        or os.path.splitext(resume_id)[1].lower() not in upload_v2.MEDIA
    ):
        return error_response(
            request=request,
            status_code=422,
            msg="简历ID不合法",
            error_type="VALIDATION_ERROR",
        )
    def session_busy():
        return any(
            item.get("session_id") == session_id and item.get("status") in {"queued", "running"}
            for records in (ACTIVE_TASKS, ACTIVE_BATCHES) for item in records.values()
        )

    if session_busy():
        return error_response(
            request=request,
            status_code=409,
            msg="系统正在处理任务，请结束后再删除简历",
            error_type="DATABASE_BUSY",
        )

    async with S1_ENGINE_LOCK:
        # State may change while another session owns the global S1 lock.
        # No await separates this recheck from the mutation below.
        if active_session_id(request) != session_id:
            return session_required_response(request)
        if ACTIVE_SESSIONS[session_id].get("resetting"):
            return session_resetting_response(request)
        superseded = superseded_write_response(session_id, request)
        if superseded is not None:
            return superseded
        if session_busy():
            return error_response(request=request, status_code=409,
                msg="系统正在处理任务，请结束后再删除简历", error_type="DATABASE_BUSY")
        indexed_ids = set(getattr(S1Engine.faiss_engine, "doc_ids", []))
        resume_path = os.path.join(RAW_RESUME_DIR, resume_id)
        exists = (
            RESUME_SESSION_OWNERS.get(resume_id) == session_id
            and (
                resume_id in indexed_ids
                or resume_id in OCR_BYPASS_RESUME_IDS
                or resume_id in RESUME_FILE_HASHES
                or os.path.isfile(resume_path)
            )
        )
        if not exists:
            return error_response(
                request=request,
                status_code=404,
                msg="简历不存在",
                error_type="RESUME_NOT_FOUND",
            )

        had_source_mapping = resume_id in RESUME_SOURCE_FILENAMES
        source_filename = RESUME_SOURCE_FILENAMES.get(resume_id, resume_id)
        previous_digest = RESUME_FILE_HASHES.get(resume_id)
        was_bypassed = resume_id in OCR_BYPASS_RESUME_IDS
        tombstone_path = (
            f"{resume_path}.{uuid.uuid4().hex[:8]}.deleting"
        )
        file_moved = False
        if os.path.isfile(resume_path):
            os.replace(resume_path, tombstone_path)
            file_moved = True

        try:
            removed_vectors = 0
            if hasattr(S1Engine.faiss_engine, "remove_documents"):
                removed_vectors = S1Engine.faiss_engine.remove_documents(
                    [resume_id]
                )
            OCR_BYPASS_RESUME_IDS.discard(resume_id)
            RESUME_SOURCE_FILENAMES.pop(resume_id, None)
            RESUME_FILE_HASHES.pop(resume_id, None)
            RESUME_SESSION_OWNERS.pop(resume_id, None)

            allowed_resume_ids = set(
                getattr(S1Engine.faiss_engine, "doc_ids", [])
            ) | OCR_BYPASS_RESUME_IDS
            save_ocr_bypass_ids(OCR_BYPASS_PATH, OCR_BYPASS_RESUME_IDS)
            save_source_filename_map(
                SOURCE_FILENAME_MAP_PATH,
                RESUME_SOURCE_FILENAMES,
                allowed_resume_ids,
            )
            save_resume_hashes(RESUME_HASH_PATH, RESUME_FILE_HASHES)
            persist_session_state()
            if hasattr(S1Engine.faiss_engine, "save_index"):
                S1Engine.faiss_engine.save_index(FAISS_INDEX_PATH)
        except Exception as error:
            logger.error(
                "[简历删除失败] "
                f"error_type={type(error).__name__}"
            )
            if file_moved and os.path.isfile(tombstone_path):
                os.replace(tombstone_path, resume_path)
            if recall_snapshot_exists():
                try:
                    S1Engine.faiss_engine.load_index(FAISS_INDEX_PATH)
                except Exception:
                    pass
            if was_bypassed:
                OCR_BYPASS_RESUME_IDS.add(resume_id)
            if had_source_mapping:
                RESUME_SOURCE_FILENAMES[resume_id] = source_filename
            if previous_digest is not None:
                RESUME_FILE_HASHES[resume_id] = previous_digest
            RESUME_SESSION_OWNERS[resume_id] = session_id
            try:
                save_ocr_bypass_ids(
                    OCR_BYPASS_PATH,
                    OCR_BYPASS_RESUME_IDS,
                )
                save_source_filename_map(
                    SOURCE_FILENAME_MAP_PATH,
                    RESUME_SOURCE_FILENAMES,
                    set(getattr(S1Engine.faiss_engine, "doc_ids", []))
                    | OCR_BYPASS_RESUME_IDS,
                )
                save_resume_hashes(
                    RESUME_HASH_PATH,
                    RESUME_FILE_HASHES,
                )
                persist_session_state()
            except Exception as rollback_error:
                logger.error(
                    "[简历删除回滚保存失败] "
                    f"error_type={type(rollback_error).__name__}"
                )
            return error_response(
                request=request,
                status_code=500,
                msg="简历删除失败",
                error_type="DATABASE_DELETE_FAILED",
            )

        if file_moved:
            try:
                os.remove(tombstone_path)
            except OSError as error:
                logger.warning(
                    "[简历文件延迟清理失败] "
                    f"error_type={type(error).__name__}"
                )
        ACTIVE_SESSIONS.get(session_id, {}).get("resume_metadata", {}).pop(resume_id, None)
        persist_session_state()
        return api_response(
            request=request,
            status_code=200,
            msg="简历已删除",
            data={
                "resume_id": resume_id,
                "source_filename": source_filename,
                "removed_vectors": removed_vectors,
            },
        )


@app.post("/api/v1/database/upload")
async def upload_database(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
):
    if active_session_id(request) is None:
        return session_required_response(request)
    if PERSISTENCE_FAILURES:
        return storage_unavailable_response(request)
    return await upload_v2.receive(upload_context(), request, background_tasks, files)


def gateway_bind_host() -> str:
    return os.getenv("RESUME_GATEWAY_HOST", "").strip() or "127.0.0.1"


if __name__ == "__main__":
    uvicorn.run(app, host=gateway_bind_host(), port=8000)
