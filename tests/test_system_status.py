import unittest
import os
from unittest.mock import patch

from src.api import system_status


class FakeResponse:
    def __init__(self, data: dict):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


class FakeAsyncClient:
    responses = {}

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def get(self, url: str):
        response = self.responses[url]
        if isinstance(response, Exception):
            raise response
        return FakeResponse(response)


class SystemStatusTestCase(unittest.IsolatedAsyncioTestCase):
    async def test_all_services_are_up_only_when_ocr_model_exists(self):
        FakeAsyncClient.responses = {
            system_status.S2_OPENAPI_URL: {"openapi": "3.1.0"},
            system_status.S3_OPENAPI_URL: {"openapi": "3.1.0"},
            system_status.OLLAMA_TAGS_URL: {
                "models": [{"name": "deepseek-ocr:latest"}],
            },
        }
        with patch.object(system_status.httpx, "AsyncClient", FakeAsyncClient):
            services = await system_status.collect_service_status(recall_ready=True)

        self.assertEqual(
            services,
            {"gateway": "up", "recall": "up", "ocr": "up", "decision": "up"},
        )

    async def test_missing_ocr_model_and_recall_are_down(self):
        FakeAsyncClient.responses = {
            system_status.S2_OPENAPI_URL: {"openapi": "3.1.0"},
            system_status.S3_OPENAPI_URL: {"openapi": "3.1.0"},
            system_status.OLLAMA_TAGS_URL: {"models": []},
        }
        with patch.object(system_status.httpx, "AsyncClient", FakeAsyncClient):
            services = await system_status.collect_service_status(recall_ready=False)

        self.assertEqual(services["recall"], "down")
        self.assertEqual(services["ocr"], "down")
        self.assertEqual(services["decision"], "up")

    async def test_health_uses_configured_adapter_model(self):
        FakeAsyncClient.responses = {
            system_status.S2_OPENAPI_URL: {"openapi": "3.1.0"},
            system_status.S3_OPENAPI_URL: {"openapi": "3.1.0"},
            system_status.OLLAMA_TAGS_URL: {
                "models": [{"name": "deepseek-ocr-adapter:v1"}],
            },
        }
        with patch.dict(
            os.environ,
            {"RESUME_OCR_MODEL": "deepseek-ocr-adapter:v1"},
            clear=True,
        ):
            with patch.object(system_status.httpx, "AsyncClient", FakeAsyncClient):
                services = await system_status.collect_service_status(
                    recall_ready=True
                )

        self.assertEqual(services["ocr"], "up")


if __name__ == "__main__":
    unittest.main()
