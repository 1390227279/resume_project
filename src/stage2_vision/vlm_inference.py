# -*- coding: utf-8 -*-
import os
import re
import sys

import httpx

# 绝对路径保护
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.api.model_contract import normalize_s2_output
from src.utils.logger import setup_logger
from src.stage2_vision.runtime_config import configured_ocr_model

logger = setup_logger(name="S2_Inference", filename="s2_inference.log")

OLLAMA_URL = "http://localhost:11434/api/generate"
DIRECT_JSON_NUM_PREDICT = 1536
OCR_TEXT_NUM_PREDICT = 2048
OCR_TEXT_PROMPT = "Extract the text in the image."
DIRECT_JSON_PROMPT = """Extract the resume into JSON.
Return only one JSON object with exactly these top-level fields:
{
  "basics": {"name": "", "label": "", "email": "", "phone": ""},
  "education": [{"institution": "", "area": "", "studyType": "", "startDate": "", "endDate": ""}],
  "work": [{"name": "", "position": "", "startDate": "", "endDate": "", "summary": ""}],
  "skills": [{"name": "", "keywords": []}]
}
Use empty strings or empty arrays for missing facts. Never guess missing information.
Do not return Markdown fences or explanatory text."""
SHORT_JSON_PROMPT = (
    "Read this resume image and output only one valid JSON object with exactly "
    "basics, education, work, and skills. Use empty strings or arrays for missing "
    "facts. Never guess and never add explanations or Markdown."
)


def _clean_ocr_output(raw_text: str) -> str:
    """剔除 DeepSeek-OCR 可能返回的定位标签，但保留正文。"""
    clean_text = re.sub(r"<\|.*?\|>", "", raw_text)
    clean_text = re.sub(r"\[\[.*?\]\]", "", clean_text)
    return clean_text.strip()


async def _generate_ocr(
    client: httpx.AsyncClient,
    img_b64: str,
    prompt: str,
    num_predict: int,
    model_name: str,
) -> str:
    response = await client.post(
        OLLAMA_URL,
        json={
            "model": model_name,
            "prompt": prompt,
            "images": [img_b64],
            "stream": False,
            "think": False,
            "options": {"num_predict": num_predict},
        },
    )
    response.raise_for_status()
    result = response.json()
    raw_text = result.get("response") or ""
    if not isinstance(raw_text, str):
        raise RuntimeError("Ollama OCR 响应中的 response 不是文本")
    return _clean_ocr_output(raw_text)


async def extract_single_page_b64(img_b64: str) -> str:
    """
    接收单页图片的 Base64 数据。

    优先尝试直接 JSON；若 DeepSeek-OCR 因复杂提示词返回空内容，自动使用
    已验证兼容的纯 OCR 提示词，交由现有 Qwen 回退路径完成结构化。
    """
    model_name = configured_ocr_model()
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            direct_output = await _generate_ocr(
                client,
                img_b64,
                DIRECT_JSON_PROMPT,
                num_predict=DIRECT_JSON_NUM_PREDICT,
                model_name=model_name,
            )
            logger.info(
                "[OCR 直接 JSON 输出] "
                f"text_length={len(direct_output)}"
            )
            direct_extraction = normalize_s2_output(direct_output)
            if direct_extraction.parsed_resume is not None:
                return direct_output

            logger.warning(
                "[OCR 提示词回退] "
                f"direct_json_valid=False, text_length={len(direct_output)}"
            )
            short_output = await _generate_ocr(
                client,
                img_b64,
                SHORT_JSON_PROMPT,
                num_predict=DIRECT_JSON_NUM_PREDICT,
                model_name=model_name,
            )
            logger.info(
                "[OCR 短 JSON 提示词重试] "
                f"text_length={len(short_output)}"
            )
            short_extraction = normalize_s2_output(short_output)
            if short_extraction.parsed_resume is not None:
                return short_output

            logger.warning(
                "[OCR 短 JSON 重试失败] "
                f"text_length={len(short_output)}"
            )
            text_output = await _generate_ocr(
                client,
                img_b64,
                OCR_TEXT_PROMPT,
                num_predict=OCR_TEXT_NUM_PREDICT,
                model_name=model_name,
            )
            logger.info(
                "[OCR 纯文本输出] "
                f"text_length={len(text_output)}"
            )
            if not text_output:
                raise RuntimeError("DeepSeek-OCR 直接 JSON、短 JSON 与纯文本输出均为空")
            return text_output
        except Exception as error:
            logger.error(
                "❌ [Ollama 推理异常] "
                f"error_type={type(error).__name__}"
            )
            raise
