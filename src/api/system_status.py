import asyncio
from typing import Any

import httpx

from src.stage2_vision.runtime_config import configured_ocr_model


S2_OPENAPI_URL = "http://127.0.0.1:8002/openapi.json"
S3_OPENAPI_URL = "http://127.0.0.1:8001/openapi.json"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
HEALTH_TIMEOUT_SECONDS = 2.0


async def _get_json(client: httpx.AsyncClient, url: str) -> dict[str, Any] | None:
    try:
        response = await client.get(url)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else None
    except (httpx.HTTPError, ValueError, TypeError):
        return None


def _ollama_has_model(data: dict[str, Any] | None, model_name: str) -> bool:
    if not data or not isinstance(data.get("models"), list):
        return False
    for model in data["models"]:
        if not isinstance(model, dict):
            continue
        name = str(model.get("name") or model.get("model") or "")
        if name == model_name or name.startswith(f"{model_name}:"):
            return True
    return False


async def collect_service_status(recall_ready: bool) -> dict[str, str]:
    timeout = httpx.Timeout(HEALTH_TIMEOUT_SECONDS)
    async with httpx.AsyncClient(timeout=timeout) as client:
        s2_openapi, s3_openapi, ollama_tags = await asyncio.gather(
            _get_json(client, S2_OPENAPI_URL),
            _get_json(client, S3_OPENAPI_URL),
            _get_json(client, OLLAMA_TAGS_URL),
        )

    ocr_ready = s2_openapi is not None and _ollama_has_model(
        ollama_tags,
        configured_ocr_model(),
    )
    return {
        "gateway": "up",
        "recall": "up" if recall_ready else "down",
        "ocr": "up" if ocr_ready else "down",
        "decision": "up" if s3_openapi is not None else "down",
    }
