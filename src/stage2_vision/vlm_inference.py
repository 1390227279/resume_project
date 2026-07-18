# -*- coding: utf-8 -*-
import os
import sys
import base64
import re
import httpx

# 绝对路径保护
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.logger import setup_logger

logger = setup_logger(name="S2_Inference", filename="s2_inference.log")

OLLAMA_URL = "http://localhost:11434/api/generate"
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


async def extract_single_page_b64(img_b64: str) -> str:
    """
    接收单页图片的 Base64 数据，异步呼叫 Ollama 容器推理并清洗坐标
    """
    payload = {
        "model": "deepseek-ocr",
        "prompt": DIRECT_JSON_PROMPT,
        "images": [img_b64],
        "stream": False,
        "options": {
            "num_predict": 16384
        }
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
            result = response.json()
            raw_text = result.get("response", "")

            logger.info(f"[OCR 原始输出] text_length={len(raw_text)}")

            # 数据脱水层：剔除所有的 <|ref|> 和 [[坐标]] 锚点
            clean_markdown = re.sub(r'<\|.*?\|>', '', raw_text)
            clean_markdown = re.sub(r'\[\[.*?\]\]', '', clean_markdown)
            return clean_markdown.strip()
        except Exception as e:
            logger.error(f"❌ [Ollama 推理异常] error_type={type(e).__name__}")
            raise
