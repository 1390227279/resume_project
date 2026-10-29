from typing import Any
import asyncio
import shutil
import uuid

import httpx

from src.api.model_contract import (
    S2ExtractionResult,
    normalize_s2_output,
    validate_ai_evaluation_output,
    validate_parsed_resume_output,
)
from src.utils.logger import logger
from src.api.schemas import ParsedResumeSchema


class AIModelServiceError(RuntimeError):
    def __init__(
        self,
        message: str,
        error_type: str = "MODEL_SERVICE_UNAVAILABLE",
        retryable: bool = True,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable


class AIModelClient:
    DRAIN_TIMEOUT_SECONDS = 30.0
    # A timed-out HTTP request does not prove its GPU worker has stopped.
    # Both models share one GPU, so any unresolved worker fences both services.
    _pending_inference: dict[tuple[str, str], set[str]] = {}
    S2_VISION_URL = "http://127.0.0.1:8002/v1/extract_resume"
    S3_DECISION_URL = "http://127.0.0.1:8001/v1/evaluate"

    @classmethod
    async def call_vision_service(cls, image_path: str, job_id: str = "") -> S2ExtractionResult:
        """
        兼容 S2 纯文本和直接 JSON 响应，统一转成内部解析结果。
        """
        logger.info("👉 [通信兵] 正向 8002 端口发送内部图片")
        await cls.require_inference_available()
        job_id = job_id or uuid.uuid4().hex
        payload = {"image_path": image_path, "job_id":job_id}
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(cls.S2_VISION_URL, json=payload, timeout=1200.0)
                resp.raise_for_status()
                result = resp.json()

                data = result.get("data")
                if result.get("code") == 200 and data is not None:
                    extraction = normalize_s2_output(data, require_facts=True)
                    if extraction.parsed_resume is None and not extraction.raw_text.strip():
                        raise AIModelServiceError("未提取到可见简历事实", error_type="MODEL_INVALID_RESPONSE", retryable=False)
                    return extraction
                logger.error(f"[S2 业务失败] code={result.get('code')}")
                raise AIModelServiceError(
                    "OCR 服务返回失败",
                    error_type="OCR_SERVICE_UNAVAILABLE",
                )
        except AIModelServiceError:
            raise
        except httpx.TimeoutException as e:
            logger.error(f"[S2 请求超时] error_type={type(e).__name__}")
            if not await cls.drain_inference(cls.S2_VISION_URL, job_id):
                error = AIModelServiceError("OCR 推理尚未退出，模型已隔离，请稍后检查")
                error.pending_inference = (cls.S2_VISION_URL, job_id)
                raise error from e
            raise AIModelServiceError(
                "OCR 服务请求超时",
                error_type="MODEL_TIMEOUT",
            ) from e
        except httpx.HTTPError as e:
            logger.error(f"[S2 网络异常] error_type={type(e).__name__}")
            if not isinstance(e, httpx.ConnectError) and not await cls.drain_inference(cls.S2_VISION_URL, job_id):
                error = AIModelServiceError("OCR 连接中断且推理未确认退出，模型已隔离")
                error.pending_inference = (cls.S2_VISION_URL, job_id)
                raise error from e
            raise AIModelServiceError(
                "OCR 服务不可用",
                error_type="OCR_SERVICE_UNAVAILABLE",
            ) from e
        except Exception as e:
            logger.error(f"[S2 响应解析异常] error_type={type(e).__name__}")
            raise AIModelServiceError(
                "OCR 服务响应不合法",
                error_type="MODEL_INVALID_RESPONSE",
                retryable=False,
            ) from e

    @classmethod
    async def call_decision_service(
        cls,
        jd_text: str,
        resume_text: str,
        parsed_resume: dict[str, Any] | None = None,
        job_id: str = "",
    ) -> dict:
        """
        直接 JSON 路径发送 ParsedResume + JD；回退路径发送 OCR 文本 + JD。
        """
        operation = "深度评估" if parsed_resume is not None else "信息抽取 + 深度评估"
        await cls.require_inference_available()
        job_id = job_id or uuid.uuid4().hex
        logger.info(f"👉 [通信兵] 正在呼叫 8001 端口执行 {operation}")
        
        payload = {
            "jd_text": jd_text,
            "resume_text": resume_text,
            "parsed_resume": parsed_resume,
            "job_id":job_id,
        }
        
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(cls.S3_DECISION_URL, json=payload, timeout=900.0)
                resp.raise_for_status()
                result = resp.json()

                data = result.get("data")
                if result.get("code") == 200 and isinstance(data, dict):
                    validated_data = {
                        "ai_evaluation": validate_ai_evaluation_output(
                            data.get("ai_evaluation")
                        )
                    }
                    if parsed_resume is None:
                        if data.get("extraction_source") == "raw_text":
                            # Raw-only scoring intentionally has no extracted
                            # detail. Do not mistake that placeholder for OCR
                            # success, nor reject an otherwise valid raw score.
                            validated_data["parsed_resume"] = ParsedResumeSchema.model_validate(
                                data.get("parsed_resume"), strict=True
                            ).model_dump()
                        else:
                            validated_data["parsed_resume"] = validate_parsed_resume_output(
                                data.get("parsed_resume")
                            )
                    for key in ("scoring_source", "extraction_source", "fallback_reason"):
                        validated_data[key] = data.get(key, "")
                    logger.info("S3评分输出校验通过")
                    return validated_data

                logger.error(f"❌ [通信兵] S3 业务报错: code={result.get('code')}")
                raise AIModelServiceError("决策模型服务返回失败")

        except AIModelServiceError:
            raise
        except httpx.TimeoutException as e:
            logger.error(f"❌ [通信兵] S3 请求超时: error_type={type(e).__name__}")
            if not await cls.drain_inference(cls.S3_DECISION_URL, job_id):
                raise AIModelServiceError("评分推理尚未退出，模型已隔离，请稍后检查") from e
            raise AIModelServiceError(
                "决策模型请求超时",
                error_type="MODEL_TIMEOUT",
            ) from e

        except httpx.HTTPError as e:
            logger.error(f"❌ [通信兵] S3 网络异常: error_type={type(e).__name__}")
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 422:
                try:
                    detail = e.response.json().get("detail", {})
                except (ValueError, AttributeError):
                    detail = {}
                if isinstance(detail, dict) and detail.get("error_type") == "MODEL_INPUT_TOO_LONG":
                    raise AIModelServiceError("岗位或简历超过评分输入长度，请精简后重新提交",
                                              error_type="MODEL_INPUT_TOO_LONG", retryable=False) from e
            if not isinstance(e, httpx.ConnectError) and not await cls.drain_inference(cls.S3_DECISION_URL, job_id):
                raise AIModelServiceError("评分连接中断且推理未确认退出，模型已隔离") from e
            raise AIModelServiceError("决策模型服务不可用") from e
        except Exception as e:
            logger.error(f"❌ [通信兵] S3 响应解析异常: error_type={type(e).__name__}")
            raise AIModelServiceError(
                "决策模型响应不合法",
                error_type="MODEL_INVALID_RESPONSE",
                retryable=False,
            ) from e

    @classmethod
    async def _inference_done(cls, service_url: str, job_id: str) -> bool:
        url = service_url.rsplit("/v1/", 1)[0] + "/v1/cancel/" + job_id
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                response = await client.post(url)
                response.raise_for_status()
                return response.json().get("done") is True
        except (httpx.HTTPError, ValueError, AttributeError):
            # An unreachable cancel endpoint is not proof that its worker exited.
            return False

    @classmethod
    def retain_inference_workspace(cls, pending: tuple[str, str], directory: str) -> None:
        cls._pending_inference.setdefault(pending, set()).add(directory)

    @classmethod
    async def require_inference_available(cls) -> None:
        for pending, directories in list(cls._pending_inference.items()):
            if not await cls._inference_done(*pending):
                raise AIModelServiceError("旧推理尚未确认退出，模型暂时隔离")
            for directory in directories:
                try:
                    shutil.rmtree(directory)
                except FileNotFoundError:
                    pass
            cls._pending_inference.pop(pending, None)

    @classmethod
    async def drain_inference(cls, service_url: str, job_id: str) -> bool:
        if not job_id:
            return True

        async def wait_done():
            while True:
                if await cls._inference_done(service_url, job_id):
                    return True
                await asyncio.sleep(1)
        try:
            return await asyncio.wait_for(wait_done(), timeout=cls.DRAIN_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            cls._pending_inference.setdefault((service_url, job_id), set())
            return False

    @classmethod
    async def cancel_inference(cls, job_id: str) -> None:
        async with httpx.AsyncClient(timeout=5) as client:
            for base in (cls.S2_VISION_URL, cls.S3_DECISION_URL):
                try:
                    await client.post(base.rsplit("/v1/", 1)[0] + "/v1/cancel/" + job_id)
                except httpx.HTTPError:
                    pass
