import asyncio
from typing import Any

import httpx

from src.stage2_vision.runtime_config import configured_ocr_model


S2_OPENAPI_URL = "http://127.0.0.1:8002/health"
S3_OPENAPI_URL = "http://127.0.0.1:8001/health"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
HEALTH_TIMEOUT_SECONDS = 2.0


async def _get_json(client: httpx.AsyncClient, url: str) -> dict[str, Any] | None:
    try:
        response = await asyncio.wait_for(client.get(url), HEALTH_TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else None
    except (asyncio.TimeoutError, httpx.HTTPError, ValueError, TypeError):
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
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        s2_openapi, s3_openapi = await asyncio.gather(
            _get_json(client, S2_OPENAPI_URL),
            _get_json(client, S3_OPENAPI_URL),
        )

    def ready(data):
        adapter = data.get('adapter') if data else None
        return bool(data and data.get('ready') is True and isinstance(adapter, str) and adapter.strip())
    return {
        "gateway": "up",
        "recall": "up" if recall_ready else "down",
        "ocr": "up" if ready(s2_openapi) else "down",
        "decision": "up" if ready(s3_openapi) else "down",
    }
