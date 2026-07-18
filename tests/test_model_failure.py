import importlib
import sys
import types
import unittest
from unittest.mock import Mock, patch

import httpx


logger_module = types.ModuleType("src.utils.logger")
logger_module.logger = Mock()
with patch.dict(sys.modules, {"src.utils.logger": logger_module}):
    ocr_client = importlib.import_module("src.api.services.ocr_client")


class FailingAsyncClient:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def post(self, *args, **kwargs):
        raise httpx.ConnectError("service unavailable")


class ModelFailureTestCase(unittest.IsolatedAsyncioTestCase):
    async def test_vision_service_network_failure_is_propagated(self):
        with patch.object(ocr_client.httpx, "AsyncClient", FailingAsyncClient):
            with self.assertRaises(ocr_client.AIModelServiceError) as raised:
                await ocr_client.AIModelClient.call_vision_service("internal-image.jpg")

        self.assertEqual(raised.exception.error_type, "OCR_SERVICE_UNAVAILABLE")
        self.assertTrue(raised.exception.retryable)

    async def test_decision_service_network_failure_is_propagated(self):
        with patch.object(ocr_client.httpx, "AsyncClient", FailingAsyncClient):
            with self.assertRaises(ocr_client.AIModelServiceError) as raised:
                await ocr_client.AIModelClient.call_decision_service("JD", "resume")

        self.assertEqual(raised.exception.error_type, "MODEL_SERVICE_UNAVAILABLE")
        self.assertTrue(raised.exception.retryable)


if __name__ == "__main__":
    unittest.main()
