# -*- coding: utf-8 -*-
import os
import sys
import base64

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.logger import setup_logger
from src.stage2_vision.vlm_inference import extract_single_page_b64

logger = setup_logger(name="S2_Router", filename="s2_router.log")

app = FastAPI(title="Nexus Core Stage2 Vision - Ollama DeepSeek-OCR")


class ExtractRequest(BaseModel):
    image_path: str


@app.post("/v1/extract_resume")
async def extract_resume(req: ExtractRequest):
    image_path = req.image_path

    if not os.path.exists(image_path):
        logger.error(f"图片不存在: {image_path}")
        raise HTTPException(status_code=404, detail=f"图片不存在: {image_path}")

    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        logger.error(f"图片读取失败: {image_path} | {e}")
        raise HTTPException(status_code=400, detail=f"图片读取失败: {e}")

    logger.info(f"接收图片, 开始 Ollama DeepSeek-OCR 推理: {image_path}")

    try:
        clean_text = await extract_single_page_b64(img_b64)
    except Exception as e:
        logger.error(f"Ollama DeepSeek-OCR 推理失败: {e}")
        raise HTTPException(status_code=500, detail=f"OCR 推理失败: {e}")

    logger.info(f"OCR 完成, 提取文本长度: {len(clean_text)} 字符")
    logger.info(f"[S2 → S3 输入内容]\n{clean_text[:3000]}")
    return {"code": 200, "data": clean_text}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
