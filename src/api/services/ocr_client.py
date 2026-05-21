import httpx
import asyncio
import json
from src.utils.logger import logger
from src.api.schemas import ParsedResumeSchema, AIEvaluationSchema

class AIModelClient:
    S2_VISION_URL = "http://127.0.0.1:8002/v1/extract_resume"
    S3_DECISION_URL = "http://127.0.0.1:8001/v1/evaluate"

    @classmethod
    async def call_vision_service(cls, image_path: str) -> str:
        """
        🚀 职责变更：S2 现在纯粹作为 OCR 引擎，只负责提取纯文本。
        """
        logger.info(f"👉 [通信兵] 正向 8002 端口发送图片 (极速 OCR 模式): {image_path}")
        payload = {"image_path": image_path}
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(cls.S2_VISION_URL, json=payload, timeout=60.0)
                resp.raise_for_status()
                result = resp.json()

                if result.get("code") == 200 and "data" in result:
                    data = result["data"]
                    # 兼容：如果 S2 头铁还是返回了 JSON，转成纯文本。如果是文本直接返回。
                    if isinstance(data, dict):
                        return json.dumps(data, ensure_ascii=False)
                    return str(data)
                return "【S2 提取失败】"
        except Exception as e:
            logger.error(f"[S2 网络/超时异常] {e}")
            return f"【S2 网络异常】{e}"

    @classmethod
    async def call_decision_service(cls, jd_text: str, resume_text: str) -> dict:
        """
        🚀 职责变更：将纯文本发给 S3，接收 S3 返回的 [结构化简历 + 评估打分] 综合体。
        """
        logger.info("👉 [通信兵] 正在呼叫 8001 端口，让 S3 大脑进行【信息抽取 + 深度评估】双线作业...")
        
        payload = {
            "jd_text": jd_text,
            "resume_text": resume_text  # 契约已改为直接发送字符串
        }
        
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(cls.S3_DECISION_URL, json=payload, timeout=180.0)
                resp.raise_for_status()
                result = resp.json()

                if result.get("code") == 200 and "data" in result:
                    logger.info("✅ [通信兵] S3 大脑完美完成【信息抽取与打分】！")
                    return result["data"] # 此时 data 中包含 parsed_resume 和 ai_evaluation 两个大件
                else:
                    logger.error(f"❌ [通信兵] S3 业务报错: {result}")
                    return cls._get_fallback_data()
                    
        except Exception as e:
            logger.error(f"❌ [通信兵] S3 网络/超时异常: {e}")
            return cls._get_fallback_data()
            
    @classmethod
    def _get_fallback_data(cls) -> dict:
        """S3 彻底崩溃时的全局保底数据"""
        return {
            "parsed_resume": ParsedResumeSchema().model_dump(),
            "ai_evaluation": AIEvaluationSchema(overall_score=60, advice="系统保护默认兜底").model_dump()
        }