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


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self.body


class SuccessfulAsyncClient:
    requests = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def post(self, url, **kwargs):
        self.requests.append((url, kwargs))
        if url.endswith("/v1/extract_resume"):
            return FakeResponse(
                {
                    "code": 200,
                    "data": {
                        "basics": {"name": "候选人"},
                        "education": [],
                        "work": [],
                        "skills": [],
                    },
                }
            )
        return FakeResponse(
            {
                "code": 200,
                "data": {
                    "ai_evaluation": {
                        "overall_score": 80,
                        "radar_dimensions": {
                            "technical": 80,
                            "experience": 80,
                            "education": 80,
                            "communication": 80,
                            "leadership": 80,
                            "stability": 80,
                        },
                        "pros": [],
                        "cons": [],
                        "advice": "",
                    }
                },
            }
        )


class ModelFailureTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        SuccessfulAsyncClient.requests.clear()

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

    async def test_vision_service_accepts_direct_json(self):
        with patch.object(ocr_client.httpx, "AsyncClient", SuccessfulAsyncClient):
            result = await ocr_client.AIModelClient.call_vision_service(
                "internal-image.jpg"
            )

        self.assertEqual(result.parse_source, "deepseek_direct_json")
        self.assertEqual(result.parsed_resume["basics"]["name"], "候选人")

    async def test_decision_service_sends_validated_resume(self):
        resume = {
            "basics": {"name": "候选人"},
            "education": [],
            "work": [],
            "skills": [],
        }
        with patch.object(ocr_client.httpx, "AsyncClient", SuccessfulAsyncClient):
            await ocr_client.AIModelClient.call_decision_service(
                "Python 岗位",
                "",
                parsed_resume=resume,
            )

        _, request = SuccessfulAsyncClient.requests[-1]
        self.assertEqual(request["json"]["parsed_resume"], resume)
        self.assertEqual(request["json"]["resume_text"], "")


if __name__ == "__main__":
    unittest.main()
