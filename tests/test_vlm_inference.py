import unittest
import os
import json
from unittest.mock import patch

from src.stage2_vision import vlm_inference


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self.body


class FakeAsyncClient:
    responses = []
    requests = []

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def post(self, url, **kwargs):
        self.requests.append((url, kwargs))
        return FakeResponse(self.responses.pop(0))


class VLMInferenceTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        FakeAsyncClient.responses = []
        FakeAsyncClient.requests = []

    async def test_direct_json_result_is_returned_without_fallback(self):
        direct_resume = {
            "basics": {"name": "", "label": "", "email": "", "phone": ""},
            "education": [],
            "work": [],
            "skills": [],
        }
        direct_output = json.dumps(direct_resume)
        FakeAsyncClient.responses = [{"response": direct_output}]

        with patch.object(vlm_inference.httpx, "AsyncClient", FakeAsyncClient):
            result = await vlm_inference.extract_single_page_b64("image-base64")

        self.assertEqual(result, direct_output)
        self.assertEqual(len(FakeAsyncClient.requests), 1)
        payload = FakeAsyncClient.requests[0][1]["json"]
        self.assertEqual(payload["prompt"], vlm_inference.DIRECT_JSON_PROMPT)
        self.assertFalse(payload["think"])
        self.assertEqual(
            payload["options"]["num_predict"],
            vlm_inference.DIRECT_JSON_NUM_PREDICT,
        )

    async def test_nonempty_invalid_json_uses_short_json_then_text_fallback(self):
        FakeAsyncClient.responses = [
            {"response": '{"basics": {'},
            {"response": "still not JSON"},
            {"response": "Candidate with Python experience"},
        ]

        with patch.object(vlm_inference.httpx, "AsyncClient", FakeAsyncClient):
            result = await vlm_inference.extract_single_page_b64("image-base64")

        self.assertEqual(result, "Candidate with Python experience")
        self.assertEqual(len(FakeAsyncClient.requests), 3)
        self.assertEqual(
            FakeAsyncClient.requests[1][1]["json"]["prompt"],
            vlm_inference.SHORT_JSON_PROMPT,
        )
        fallback_payload = FakeAsyncClient.requests[2][1]["json"]
        self.assertEqual(fallback_payload["prompt"], vlm_inference.OCR_TEXT_PROMPT)
        self.assertEqual(
            fallback_payload["options"]["num_predict"],
            vlm_inference.OCR_TEXT_NUM_PREDICT,
        )

    async def test_empty_direct_json_uses_compatible_text_prompt(self):
        FakeAsyncClient.responses = [
            {"response": ""},
            {"response": ""},
            {"response": "<|ref|>Candidate: Test User[[1,2,3,4]]"},
        ]

        with patch.object(vlm_inference.httpx, "AsyncClient", FakeAsyncClient):
            result = await vlm_inference.extract_single_page_b64("image-base64")

        self.assertEqual(result, "Candidate: Test User")
        self.assertEqual(len(FakeAsyncClient.requests), 3)
        fallback_payload = FakeAsyncClient.requests[2][1]["json"]
        self.assertEqual(fallback_payload["prompt"], vlm_inference.OCR_TEXT_PROMPT)

    async def test_both_empty_outputs_raise_an_error(self):
        FakeAsyncClient.responses = [
            {"response": ""},
            {"response": ""},
            {"response": ""},
        ]

        with patch.object(vlm_inference.httpx, "AsyncClient", FakeAsyncClient):
            with self.assertRaisesRegex(RuntimeError, "直接 JSON、短 JSON 与纯文本输出均为空"):
                await vlm_inference.extract_single_page_b64("image-base64")

    async def test_configured_adapter_model_is_sent_to_ollama(self):
        FakeAsyncClient.responses = [
            {"response": "adapter output"},
            {"response": "adapter short output"},
            {"response": "adapter text output"},
        ]

        with patch.dict(
            os.environ,
            {"RESUME_OCR_MODEL": "deepseek-ocr-adapter:v1"},
            clear=True,
        ):
            with patch.object(vlm_inference.httpx, "AsyncClient", FakeAsyncClient):
                await vlm_inference.extract_single_page_b64("image-base64")

        payload = FakeAsyncClient.requests[0][1]["json"]
        self.assertEqual(payload["model"], "deepseek-ocr-adapter:v1")


if __name__ == "__main__":
    unittest.main()
