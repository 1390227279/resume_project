import uvicorn
import asyncio
import uuid
import os
import tempfile
import time
from datetime import datetime, timezone
import fitz  # PyMuPDF
from PIL import Image  # 引入图像处理库，用于拼接长图
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request, UploadFile, File
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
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
from src.api.services.ocr_client import AIModelClient, AIModelServiceError
from src.api.source_filename_store import (
    load_source_filename_map,
    save_source_filename_map,
)
from src.api.ocr_bypass_store import (
    load_ocr_bypass_ids,
    save_ocr_bypass_ids,
)
from src.api.system_status import collect_service_status
from src.api.task_events import (
    build_heartbeat_event,
    build_progress_event,
    build_terminal_event,
    next_event_id,
    stage_name,
)
from src.api.upload_security import (
    UploadValidationError,
    configured_non_negative_int,
    safe_display_filename,
    save_pdf_upload,
    validate_upload_metadata,
)

from src.stage1_recall.extractor import PDFExtractor
from src.stage1_recall.vectorizer import ResumeVectorizer
from src.stage1_recall.faiss_engine import FAISSEngine

ACTIVE_TASKS: Dict[str, Dict[str, Any]] = {}
ACTIVE_BATCHES: Dict[str, Dict[str, Any]] = {}
RESUME_SOURCE_FILENAMES: Dict[str, str] = {}
OCR_BYPASS_RESUME_IDS: set[str] = set()
S1_ENGINE_LOCK = asyncio.Lock()
RAW_RESUME_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/raw_resumes"))
VECTOR_DB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/vector_db"))
FAISS_INDEX_PATH = os.path.join(VECTOR_DB_DIR, "faiss_index.bin")
SOURCE_FILENAME_MAP_PATH = os.path.join(VECTOR_DB_DIR, "source_filenames.json")
OCR_BYPASS_PATH = os.path.join(VECTOR_DB_DIR, "ocr_bypass.json")
MAX_FILE_SIZE_MB = configured_non_negative_int("RESUME_MAX_FILE_SIZE_MB", default=10)
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_FILES_PER_BATCH = configured_non_negative_int("RESUME_MAX_FILES_PER_BATCH", default=20)
TASK_TIMEOUT_SECONDS = configured_non_negative_int("TASK_TIMEOUT_SECONDS", default=0)
SSE_POLL_SECONDS = 0.5
SSE_HEARTBEAT_SECONDS = 15.0
OCR_PAGE_MODE = os.getenv("RESUME_OCR_PAGE_MODE", "full").strip().lower()
if OCR_PAGE_MODE not in {"full", "thirds"}:
    OCR_PAGE_MODE = "full"

class S1Engine:
    extractor = None
    vectorizer = None
    faiss_engine = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 [主网关] 正在装载 Stage 1 算力防火墙...")
    S1Engine.extractor = PDFExtractor()
    S1Engine.vectorizer = ResumeVectorizer()
    S1Engine.faiss_engine = FAISSEngine(dimension=512, use_gpu=True)

    index_loaded = False
    try:
        if hasattr(S1Engine.faiss_engine, 'load_index') and os.path.exists(FAISS_INDEX_PATH):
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

    try:
        allowed_resume_ids = set(
            getattr(S1Engine.faiss_engine, "doc_ids", [])
        ) | OCR_BYPASS_RESUME_IDS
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

    logger.info(
        "✅ [主网关] 引擎就绪！"
        f" OCR旁路简历数量={len(OCR_BYPASS_RESUME_IDS)}"
    )
    yield
    logger.info("🛑 [主网关] 正在关闭...")

app = FastAPI(title="Nexus Core API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request_id = ensure_request_id(request)
    response = await call_next(request)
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
    services = await collect_service_status(recall_ready)
    is_healthy = all(status == "up" for status in services.values())
    status_code = 200 if is_healthy else 503
    health_data = {
        "status": "ok" if is_healthy else "degraded",
        "services": services,
    }
    if not is_healthy:
        return error_response(
            request=request,
            status_code=503,
            msg="部分服务不可用",
            error_type="MODEL_SERVICE_UNAVAILABLE",
            retryable=True,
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
            "accepted_file_types": ["application/pdf"],
            "max_file_size_mb": MAX_FILE_SIZE_MB,
            "max_files_per_batch": MAX_FILES_PER_BATCH,
            "target_count_min": 1,
            "target_count_max": 50,
            "task_timeout_seconds": TASK_TIMEOUT_SECONDS,
            "ocr_page_mode": OCR_PAGE_MODE,
        },
    )


async def extract_recalled_resume(filename: str) -> dict[str, Any]:
    pdf_path = os.path.join(RAW_RESUME_DIR, filename)
    if not os.path.exists(pdf_path):
        raise FileNotFoundError("召回的简历文件不存在")

    native_pdf_text = S1Engine.extractor.extract_text(pdf_path)

    img_uuid = uuid.uuid4().hex[:8]
    resume_parts = []
    with fitz.open(pdf_path) as doc:
        max_pages = min(len(doc), 3)
        for page_num in range(max_pages):
            page = doc.load_page(page_num)
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            h, w = pix.height, pix.width

            page_dict = page.get_text("dict")
            scale_y = h / page.rect.height
            regions = ocr_page_regions(h, OCR_PAGE_MODE)

            for region_index, (y0, y1) in enumerate(regions):
                page_image = img if y0 == 0 and y1 == h else img.crop((0, y0, w, y1))
                image_name = (
                    f"{img_uuid}_p{page_num}_r{region_index}_{filename}.jpg"
                )
                image_path = os.path.join(tempfile.gettempdir(), image_name)
                page_image.save(image_path, "JPEG", quality=92)

                ocr_failed = False
                try:
                    extraction = await AIModelClient.call_vision_service(image_path)
                except AIModelServiceError as error:
                    ocr_failed = True
                    logger.warning(
                        f"[P{page_num}R{region_index}] OCR 请求失败，"
                        f"使用 PDF 文本层兜底: error_type={error.error_type}"
                    )
                    extraction = S2ExtractionResult(
                        parse_source=QWEN_FALLBACK_SOURCE,
                        raw_text="",
                    )
                finally:
                    if os.path.exists(image_path):
                        os.remove(image_path)

                if (
                    extraction.parsed_resume is None
                    and (
                        ocr_failed
                        or len(extraction.raw_text.strip()) < 20
                    )
                ):
                    logger.info(
                        f"[P{page_num}R{region_index}] OCR 文本过短, "
                        "PyMuPDF 精准兜底"
                    )
                    y0_pdf = y0 / scale_y
                    y1_pdf = y1 / scale_y
                    extraction = pdf_strip_fallback(
                        page_dict,
                        y0_pdf,
                        y1_pdf,
                    )
                elif extraction.parsed_resume is not None:
                    logger.info(
                        f"[P{page_num}R{region_index}] 直接 JSON 校验通过"
                    )
                else:
                    logger.info(
                        f"[P{page_num}R{region_index}] OCR 文本完成 "
                        f"(text_length={len(extraction.raw_text)})"
                    )

                resume_parts.append(extraction)

    combined = combine_s2_results(resume_parts)
    ocr_text_length = len(combined.raw_text)
    combined = prefer_native_pdf_text(combined, native_pdf_text)
    if combined.raw_text == native_pdf_text.strip() and ocr_text_length != len(
        combined.raw_text
    ):
        logger.info(
            "[PDF 文本层兜底] "
            f"native_text_length={len(combined.raw_text)}, "
            f"ocr_text_length={ocr_text_length}"
        )
    if combined.parsed_resume is None and not combined.raw_text.strip():
        raise AIModelServiceError(
            "OCR 未能识别简历内容",
            error_type="MODEL_INVALID_RESPONSE",
            retryable=False,
        )

    return {
        "resume_id": filename,
        "source_filename": RESUME_SOURCE_FILENAMES.get(filename, filename),
        "raw_text": combined.raw_text,
        "parsed_resume": combined.parsed_resume,
        "parse_source": combined.parse_source,
    }

async def pipeline_worker(task_id: str, jd_text: str, target_count: int):
    task = ACTIVE_TASKS[task_id]
    top_candidates = []
    task.update({"status": "running"})
    
    try:
        # --- 漏斗 1: 极速召回 ---
        task.update({"stage": 1, "progress": 10, "msg": "FAISS 向量检索中..."})
        async with S1_ENGINE_LOCK:
            indexed_resume_ids = set(
                getattr(S1Engine.faiss_engine, "doc_ids", [])
            )
            if indexed_resume_ids:
                jd_tensor = S1Engine.vectorizer.encode([jd_text])
                jd_vector_np = (
                    jd_tensor.cpu().numpy()
                    if hasattr(jd_tensor, "cpu")
                    else jd_tensor.numpy()
                )
                search_results = S1Engine.faiss_engine.search(
                    jd_vector_np,
                    top_k=target_count,
                )
            else:
                search_results = []
            bypass_filenames = sorted(
                resume_id
                for resume_id in OCR_BYPASS_RESUME_IDS
                if os.path.isfile(os.path.join(RAW_RESUME_DIR, resume_id))
            )

        recalled_filenames = [res["resume_id"] for res in search_results]
        selected_filenames = list(
            dict.fromkeys(recalled_filenames + bypass_filenames)
        )
        initial_resume_ids = indexed_resume_ids | set(bypass_filenames)
        task["pool_stats"] = {
            "initial_count": len(initial_resume_ids),
            "survived_count": len(selected_filenames),
            "ocr_bypass_count": len(bypass_filenames),
        }
        
        if not selected_filenames:
            raise ValueError("候选简历池为空！请确认是否已入库简历。")
            
        task.update({"progress": 25})
        
        # --- 漏斗 2: 视觉提取 (处理多页长图) ---
        task.update({"stage": 2, "progress": 25, "msg": "DeepSeek-OCR 简历解析中..."})
        parsed_results = []
        candidate_failures = []
        for idx, filename in enumerate(selected_filenames):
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
                task.update(
                    {
                        "progress": scaled_progress(
                            25,
                            45,
                            idx + 1,
                            len(selected_filenames),
                        )
                    }
                )

        if not parsed_results:
            aggregate_error = aggregate_candidate_error(candidate_failures)
            task.update(
                {
                    "candidate_summary": candidate_summary(
                        len(selected_filenames),
                        0,
                        candidate_failures,
                    ),
                    "candidate_errors": candidate_failures,
                }
            )
            raise AIModelServiceError(
                aggregate_error["message"],
                error_type=aggregate_error["type"],
                retryable=aggregate_error["retryable"],
            )

        # --- 漏斗 3: 逻辑精排 (直接 JSON 只评估，其他路径联合抽取) ---
        task.update({"stage": 3, "progress": 70, "msg": "Qwen-7B 结构校验与评估中..."})

        # 🚀 并行化：asyncio.gather 同时向 S3 发起全部请求，流水线吞吐提升 N 倍
        async def evaluate_one(item):
            s3_output = await AIModelClient.call_decision_service(
                jd_text,
                item["raw_text"],
                parsed_resume=item["parsed_resume"],
            )
            return item, s3_output

        s3_coros = [evaluate_one(item) for item in parsed_results]
        s3_results = await asyncio.gather(*s3_coros, return_exceptions=True)

        for idx, result in enumerate(s3_results):
            item = parsed_results[idx]
            if isinstance(result, Exception):
                logger.error(
                    f"[S3 并行请求失败] idx={idx}, "
                    f"error_type={type(result).__name__}"
                )
                candidate_failures.append(
                    build_candidate_failure(
                        item["resume_id"],
                        item["source_filename"],
                        "decision",
                        result,
                    )
                )
            else:
                try:
                    result_item, s3_output = result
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
                        parse_source=result_item["parse_source"],
                        ai_evaluation=ai_eval,
                        parsed_resume=parsed_res,
                    )
                    top_candidates.append(candidate.model_dump())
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
            task.update(
                {
                    "progress": scaled_progress(
                        70,
                        29,
                        idx + 1,
                        len(parsed_results),
                    )
                }
            )

        if not top_candidates:
            aggregate_error = aggregate_candidate_error(candidate_failures)
            task.update(
                {
                    "candidate_summary": candidate_summary(
                        len(selected_filenames),
                        0,
                        candidate_failures,
                    ),
                    "candidate_errors": candidate_failures,
                }
            )
            raise AIModelServiceError(
                aggregate_error["message"],
                error_type=aggregate_error["type"],
                retryable=aggregate_error["retryable"],
            )

        # --- 收尾 ---
        top_candidates.sort(key=lambda x: x["ai_evaluation"].get("overall_score", 0), reverse=True)
        summary = candidate_summary(
            len(selected_filenames),
            len(top_candidates),
            candidate_failures,
        )
        task.update({
            "status": "succeeded",
            "stage": 4,
            "is_done": True,
            "results": top_candidates,
            "msg": "评估完成" if not candidate_failures else "评估完成，部分候选人处理失败",
            "progress": 100,
            "error": None,
            "candidate_summary": summary,
            "candidate_errors": candidate_failures,
        })

    except AIModelServiceError as e:
        logger.error(
            f"❌ [流水线模型服务异常] error_type={e.error_type}"
        )
        task.update({
            "status": "failed",
            "is_done": True,
            "msg": str(e),
            "error": {
                "type": e.error_type,
                "message": str(e),
                "retryable": e.retryable,
            },
        })
    except Exception as e:
        logger.error(f"❌ [流水线异常] error_type={type(e).__name__}")
        task.update({
            "status": "failed",
            "is_done": True,
            "msg": "任务处理失败",
            "error": {
                "type": "INTERNAL_ERROR",
                "message": "任务处理失败",
                "retryable": False,
            },
        })
    finally:
        logger.info(f"🧹 [{task_id}] 流水线结束，触发 V100 显存清理...")
        VRAMMonitor.check_and_clean(threshold_mb=28000)


def create_task_record(
    jd_text: str,
    target_count: int,
    retry_of: str | None = None,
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
        "event_sequence": 0,
        "request": {
            "jd_text": jd_text,
            "target_count": target_count,
        },
    }
    ACTIVE_TASKS[task_id] = task
    return task_id, task

@app.post("/api/v1/task/submit")
async def submit_task(
    req: TaskSubmitRequest,
    background_tasks: BackgroundTasks,
    request: Request,
):
    task_id, task = create_task_record(req.jd_text, req.target_count)
    background_tasks.add_task(pipeline_worker, task_id, req.jd_text, req.target_count)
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
    source_task = ACTIVE_TASKS.get(task_id)
    if source_task is None:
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

    new_task_id, new_task = create_task_record(
        jd_text,
        target_count,
        retry_of=task_id,
    )
    background_tasks.add_task(
        pipeline_worker,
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

@app.get("/api/v1/task/stream/{task_id}")
async def stream_task_progress(task_id: str, request: Request):
    if task_id not in ACTIVE_TASKS:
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
    task = ACTIVE_TASKS.get(task_id)
    if task is None:
        return error_response(
            request=request,
            status_code=404,
            msg="任务不存在",
            error_type="TASK_NOT_FOUND",
        )
    if task.get("status") == "failed":
        task_error = task.get("error") or {}
        error_type = task_error.get("type", "INTERNAL_ERROR")
        status_code = {
            "MODEL_TIMEOUT": 504,
            "MODEL_SERVICE_UNAVAILABLE": 503,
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
    task = ACTIVE_TASKS.get(task_id)
    if task is None:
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
    if task.get("status") == "failed":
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
    texts = []
    doc_ids = []
    pending_filenames = []
    bypass_uploads = []

    for saved_upload in saved_uploads:
        try:
            text = S1Engine.extractor.extract_text(saved_upload.path)
        except Exception as e:
            logger.error(
                f"❌ [入库文本提取失败] batch_id={batch_id}, "
                f"error_type={type(e).__name__}"
            )
            text = ""

        if text and len(text) > 20:
            texts.append(text)
            doc_ids.append(saved_upload.internal_filename)
            pending_filenames.append(saved_upload.source_filename)
        else:
            bypass_uploads.append(saved_upload)

    if bypass_uploads:
        new_bypass_ids = {
            saved_upload.internal_filename
            for saved_upload in bypass_uploads
        }
        OCR_BYPASS_RESUME_IDS.update(new_bypass_ids)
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
            batch["processed"] += len(bypass_uploads)
            batch["succeeded"] += len(bypass_uploads)
            batch["bypassed"] = batch.get("bypassed", 0) + len(
                bypass_uploads
            )
        except Exception as error:
            OCR_BYPASS_RESUME_IDS.difference_update(new_bypass_ids)
            logger.error(
                f"❌ [OCR旁路登记失败] batch_id={batch_id}, "
                f"error_type={type(error).__name__}"
            )
            batch["processed"] += len(bypass_uploads)
            batch["failed"] += len(bypass_uploads)
            batch["errors"].extend(
                {
                    "filename": saved_upload.source_filename,
                    "reason": "OCR_BYPASS_PERSIST_FAILED",
                }
                for saved_upload in bypass_uploads
            )

    if texts:
        try:
            vectors_np, expanded_doc_ids = S1Engine.vectorizer.encode_resumes(
                texts,
                doc_ids,
            )
            if vectors_np is None:
                raise RuntimeError("向量化未返回结果")
            S1Engine.faiss_engine.build_index(vectors_np, expanded_doc_ids)
            save_source_filename_map(
                SOURCE_FILENAME_MAP_PATH,
                RESUME_SOURCE_FILENAMES,
                set(S1Engine.faiss_engine.doc_ids)
                | OCR_BYPASS_RESUME_IDS,
            )
            if hasattr(S1Engine.faiss_engine, "save_index"):
                S1Engine.faiss_engine.save_index(FAISS_INDEX_PATH)
            batch["processed"] += len(texts)
            batch["succeeded"] += len(texts)
        except Exception as e:
            logger.error(
                f"❌ [入库向量化失败] batch_id={batch_id}, "
                f"error_type={type(e).__name__}"
            )
            batch["processed"] += len(texts)
            batch["failed"] += len(texts)
            batch["errors"].extend(
                {
                    "filename": filename,
                    "reason": "INDEXING_FAILED",
                }
                for filename in pending_filenames
            )

    batch["status"] = "succeeded" if batch["succeeded"] > 0 else "failed"


async def process_upload_batch(batch_id: str, saved_uploads: list[Any]):
    async with S1_ENGINE_LOCK:
        await asyncio.to_thread(
            _process_upload_batch_sync,
            batch_id,
            saved_uploads,
        )


@app.get("/api/v1/database/batch/{batch_id}")
async def get_batch_status(batch_id: str, request: Request):
    batch = ACTIVE_BATCHES.get(batch_id)
    if batch is None:
        return error_response(
            request=request,
            status_code=404,
            msg="入库批次不存在",
            error_type="BATCH_NOT_FOUND",
        )
    return api_response(
        request=request,
        status_code=200,
        msg="操作成功",
        data={
            "batch_id": batch_id,
            "status": batch["status"],
            "total": batch["total"],
            "processed": batch["processed"],
            "succeeded": batch["succeeded"],
            "failed": batch["failed"],
            "bypassed": batch.get("bypassed", 0),
            "errors": batch["errors"],
        },
    )


@app.post("/api/v1/database/upload")
async def upload_database(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
):
    logger.info(f"📥 收到 {len(files)} 份简历上传请求，开始安全落盘...")
    saved_uploads = []
    rejected = []
    seen_filenames = set()

    for index, file in enumerate(files):
        display_filename = safe_display_filename(file.filename)
        try:
            source_filename = validate_upload_metadata(file.filename, file.content_type)
            normalized_filename = source_filename.casefold()
            if normalized_filename in seen_filenames:
                raise UploadValidationError("DUPLICATE_FILENAME")
            if MAX_FILES_PER_BATCH > 0 and index >= MAX_FILES_PER_BATCH:
                raise UploadValidationError("TOO_MANY_FILES")

            saved_upload = await save_pdf_upload(
                file,
                RAW_RESUME_DIR,
                max_size_bytes=MAX_FILE_SIZE_BYTES,
            )
            seen_filenames.add(normalized_filename)
            RESUME_SOURCE_FILENAMES[
                saved_upload.internal_filename
            ] = saved_upload.source_filename
            saved_uploads.append(saved_upload)
        except UploadValidationError as e:
            rejected.append({"filename": display_filename, "reason": e.reason})

    if not saved_uploads:
        return error_response(
            request=request,
            status_code=422,
            msg="所有文件均被拒绝",
            error_type="VALIDATION_ERROR",
            details=rejected,
        )

    batch_id = f"BATCH_{uuid.uuid4().hex[:12].upper()}"
    ACTIVE_BATCHES[batch_id] = {
        "status": "queued",
        "total": len(saved_uploads),
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "bypassed": 0,
        "errors": [],
    }
    background_tasks.add_task(process_upload_batch, batch_id, saved_uploads)
    return api_response(
        request=request,
        status_code=202,
        msg="文件已接收，正在入库",
        data={
            "batch_id": batch_id,
            "accepted_count": len(saved_uploads),
            "rejected": rejected,
        },
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
