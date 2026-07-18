from typing import Any

import httpx

from src.api.model_contract import (
    S2ExtractionResult,
    normalize_s2_output,
    validate_ai_evaluation_output,
    validate_parsed_resume_output,
)
from src.utils.logger import logger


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
    S2_VISION_URL = "http://127.0.0.1:8002/v1/extract_resume"
    S3_DECISION_URL = "http://127.0.0.1:8001/v1/evaluate"

    @classmethod
    async def call_vision_service(cls, image_path: str) -> S2ExtractionResult:
        """
        兼容 S2 纯文本和直接 JSON 响应，统一转成内部解析结果。
        """
        logger.info("👉 [通信兵] 正向 8002 端口发送内部图片")
        payload = {"image_path": image_path}
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(cls.S2_VISION_URL, json=payload, timeout=60.0)
                resp.raise_for_status()
                result = resp.json()

                data = result.get("data")
                if result.get("code") == 200 and data is not None:
                    return normalize_s2_output(data)
                logger.error(f"[S2 业务失败] code={result.get('code')}")
                raise AIModelServiceError(
                    "OCR 服务返回失败",
                    error_type="OCR_SERVICE_UNAVAILABLE",
                )
        except AIModelServiceError:
            raise
        except httpx.TimeoutException as e:
            logger.error(f"[S2 请求超时] error_type={type(e).__name__}")
            raise AIModelServiceError(
                "OCR 服务请求超时",
                error_type="MODEL_TIMEOUT",
            ) from e
        except httpx.HTTPError as e:
            logger.error(f"[S2 网络异常] error_type={type(e).__name__}")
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
    ) -> dict:
        """
        直接 JSON 路径发送 ParsedResume + JD；回退路径发送 OCR 文本 + JD。
        """
        operation = "深度评估" if parsed_resume is not None else "信息抽取 + 深度评估"
        logger.info(f"👉 [通信兵] 正在呼叫 8001 端口执行 {operation}")
        
        payload = {
            "jd_text": jd_text,
            "resume_text": resume_text,
            "parsed_resume": parsed_resume,
        }
        
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(cls.S3_DECISION_URL, json=payload, timeout=180.0)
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
                        validated_data["parsed_resume"] = (
                            validate_parsed_resume_output(
                                data.get("parsed_resume")
                            )
                        )
                    logger.info("✅ [通信兵] S3 大脑完美完成【信息抽取与打分】！")
                    return validated_data

                logger.error(f"❌ [通信兵] S3 业务报错: code={result.get('code')}")
                raise AIModelServiceError("决策模型服务返回失败")

        except AIModelServiceError:
            raise
        except httpx.TimeoutException as e:
            logger.error(f"❌ [通信兵] S3 请求超时: error_type={type(e).__name__}")
            raise AIModelServiceError(
                "决策模型请求超时",
                error_type="MODEL_TIMEOUT",
            ) from e
        except httpx.HTTPError as e:
            logger.error(f"❌ [通信兵] S3 网络异常: error_type={type(e).__name__}")
            raise AIModelServiceError("决策模型服务不可用") from e
        except Exception as e:
            logger.error(f"❌ [通信兵] S3 响应解析异常: error_type={type(e).__name__}")
            raise AIModelServiceError(
                "决策模型响应不合法",
                error_type="MODEL_INVALID_RESPONSE",
                retryable=False,
            ) from e
