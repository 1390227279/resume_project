import importlib
import json
import sys
import types
import unittest
from unittest.mock import Mock, patch

from fastapi import BackgroundTasks, Request

from src.api.schemas import TaskSubmitRequest


def fake_module(name: str, **attributes):
    module = types.ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    return module


class FakeModelServiceError(RuntimeError):
    error_type = "MODEL_SERVICE_UNAVAILABLE"
    retryable = True


gateway_dependencies = {
    "fitz": fake_module("fitz"),
    "src.utils.logger": fake_module("src.utils.logger", logger=Mock()),
    "src.utils.gpu_monitor": fake_module(
        "src.utils.gpu_monitor",
        VRAMMonitor=Mock(),
    ),
    "src.api.services.ocr_client": fake_module(
        "src.api.services.ocr_client",
        AIModelClient=Mock(),
        AIModelServiceError=FakeModelServiceError,
    ),
    "src.stage1_recall.extractor": fake_module(
        "src.stage1_recall.extractor",
        PDFExtractor=Mock(),
    ),
    "src.stage1_recall.vectorizer": fake_module(
        "src.stage1_recall.vectorizer",
        ResumeVectorizer=Mock(),
    ),
    "src.stage1_recall.faiss_engine": fake_module(
        "src.stage1_recall.faiss_engine",
        FAISSEngine=Mock(),
    ),
}

with patch.dict(sys.modules, gateway_dependencies):
    gateway = importlib.import_module("src.api.main")


def make_request(path: str) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "headers": [],
            "query_string": b"",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "root_path": "",
        }
    )


def response_body(response) -> dict:
    return json.loads(response.body.decode("utf-8"))


class GatewayContractTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        gateway.ACTIVE_TASKS.clear()

    async def test_capabilities_use_confirmed_upload_limits(self):
        response = await gateway.get_system_capabilities(
            make_request("/api/v1/system/capabilities")
        )
        body = response_body(response)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["data"]["max_file_size_mb"], 10)
        self.assertEqual(body["data"]["max_files_per_batch"], 20)
        self.assertEqual(body["data"]["task_timeout_seconds"], 0)

    async def test_submit_returns_accepted_task_contract(self):
        response = await gateway.submit_task(
            TaskSubmitRequest(jd_text="Python", target_count=1),
            BackgroundTasks(),
            make_request("/api/v1/task/submit"),
        )
        body = response_body(response)

        self.assertEqual(response.status_code, 202)
        self.assertEqual(body["code"], 202)
        self.assertEqual(body["data"]["status"], "queued")
        self.assertTrue(body["data"]["created_at"].endswith("Z"))
        self.assertIn(body["data"]["task_id"], gateway.ACTIVE_TASKS)

    async def test_task_status_uses_standard_response(self):
        gateway.ACTIVE_TASKS["TASK_TEST"] = {
            "status": "running",
            "stage": 2,
            "progress": 45,
            "msg": "OCR",
        }
        response = await gateway.get_task_status(
            "TASK_TEST",
            make_request("/api/v1/task/TASK_TEST"),
        )
        body = response_body(response)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["data"]["stage"], "ocr")
        self.assertEqual(body["data"]["progress"], 45)
        self.assertTrue(body["request_id"].startswith("REQ_"))


if __name__ == "__main__":
    unittest.main()
