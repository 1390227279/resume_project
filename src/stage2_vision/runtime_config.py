import os
import re

from src.stage2_vision.adapter_contract import (
    OLLAMA_MODEL_PATTERN,
    load_adapter_manifest,
)


DEFAULT_OCR_MODEL = "deepseek-ocr"
OCR_MODEL_ENV = "RESUME_OCR_MODEL"
OCR_ADAPTER_MANIFEST_ENV = "RESUME_OCR_ADAPTER_MANIFEST"


def configured_ocr_model() -> str:
    manifest_path = os.getenv(OCR_ADAPTER_MANIFEST_ENV, "").strip()
    if manifest_path:
        return load_adapter_manifest(manifest_path).runtime_model

    model_name = os.getenv(OCR_MODEL_ENV, DEFAULT_OCR_MODEL).strip()
    if not re.fullmatch(OLLAMA_MODEL_PATTERN, model_name):
        raise ValueError("RESUME_OCR_MODEL 不是合法的 Ollama 模型标签")
    return model_name
