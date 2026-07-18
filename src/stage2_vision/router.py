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

from src.api.model_contract import normalize_s2_output
from src.utils.logger import setup_logger
from src.stage2_vision.vlm_inference import extract_single_page_b64

logger = setup_logger(name="S2_Router", filename="s2_router.log")

app = FastAPI(title="Nexus Core Stage2 Vision - Ollama DeepSeek-OCR")


class ExtractRequest(BaseModel):
    image_path: str


@app.post("/v1/extract_resume")
async def extract_resume(req: ExtractRequest):
    image_path = req.image_path
    image_id = os.path.basename(image_path)

    if not os.path.exists(image_path):
        logger.error(f"图片不存在: image_id={image_id}")
        raise HTTPException(status_code=404, detail="图片不存在")

    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        logger.error(
            f"图片读取失败: image_id={image_id}, "
            f"error_type={type(e).__name__}"
        )
        raise HTTPException(status_code=400, detail="图片读取失败")

    logger.info(f"接收图片, 开始 OCR 推理: image_id={image_id}")

    try:
        model_output = await extract_single_page_b64(img_b64)
    except Exception as e:
        logger.error(
            f"OCR 推理失败: image_id={image_id}, "
            f"error_type={type(e).__name__}"
        )
        raise HTTPException(status_code=500, detail="OCR 推理失败")

    logger.info(
        f"OCR 完成: image_id={image_id}, output_length={len(model_output)}"
    )
    extraction = normalize_s2_output(model_output)
    return {
        "code": 200,
        "data": {
            "parse_source": extraction.parse_source,
            "raw_text": extraction.raw_text,
            "parsed_resume": extraction.parsed_resume,
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
