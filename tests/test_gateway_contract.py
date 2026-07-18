import importlib
import json
import sys
import types
import unittest
from types import SimpleNamespace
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
        gateway.ACTIVE_BATCHES.clear()
        gateway.RESUME_SOURCE_FILENAMES.clear()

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

    async def test_retry_creates_new_task_id(self):
        source_id, source_task = gateway.create_task_record("Python", 1)
        source_task.update(
            {
                "status": "failed",
                "is_done": True,
                "error": {
                    "type": "MODEL_SERVICE_UNAVAILABLE",
                    "message": "模型服务不可用",
                    "retryable": True,
                },
            }
        )

        response = await gateway.retry_task(
            source_id,
            BackgroundTasks(),
            make_request(f"/api/v1/task/retry/{source_id}"),
        )
        body = response_body(response)
        new_task_id = body["data"]["task_id"]

        self.assertEqual(response.status_code, 202)
        self.assertNotEqual(new_task_id, source_id)
        self.assertEqual(body["data"]["retry_of"], source_id)
        self.assertEqual(gateway.ACTIVE_TASKS[new_task_id]["status"], "queued")
        self.assertEqual(gateway.ACTIVE_TASKS[new_task_id]["retry_of"], source_id)

    async def test_non_retryable_task_is_rejected(self):
        source_id, source_task = gateway.create_task_record("Python", 1)
        source_task.update(
            {
                "status": "failed",
                "error": {
                    "type": "INTERNAL_ERROR",
                    "message": "任务处理失败",
                    "retryable": False,
                },
            }
        )

        response = await gateway.retry_task(
            source_id,
            BackgroundTasks(),
            make_request(f"/api/v1/task/retry/{source_id}"),
        )
        body = response_body(response)

        self.assertEqual(response.status_code, 409)
        self.assertEqual(body["error"]["type"], "TASK_NOT_RETRYABLE")

    async def test_upload_batch_tracks_successful_indexing(self):
        batch_id = "BATCH_TEST"
        gateway.ACTIVE_BATCHES[batch_id] = {
            "status": "queued",
            "total": 1,
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "errors": [],
        }
        gateway.S1Engine.extractor = Mock()
        gateway.S1Engine.extractor.extract_text.return_value = "valid resume text " * 3
        gateway.S1Engine.vectorizer = Mock()
        gateway.S1Engine.vectorizer.encode_resumes.return_value = (
            "vectors",
            ["RESUME_TEST.pdf"],
        )
        gateway.S1Engine.faiss_engine = Mock()
        saved_upload = SimpleNamespace(
            path="internal/path.pdf",
            internal_filename="RESUME_TEST.pdf",
            source_filename="candidate.pdf",
        )

        await gateway.process_upload_batch(batch_id, [saved_upload])
        batch = gateway.ACTIVE_BATCHES[batch_id]

        self.assertEqual(batch["status"], "succeeded")
        self.assertEqual(batch["processed"], 1)
        self.assertEqual(batch["succeeded"], 1)
        self.assertEqual(batch["failed"], 0)

        response = await gateway.get_batch_status(
            batch_id,
            make_request(f"/api/v1/database/batch/{batch_id}"),
        )
        body = response_body(response)
        self.assertEqual(body["data"]["status"], "succeeded")
        self.assertEqual(body["data"]["total"], 1)


if __name__ == "__main__":
    unittest.main()
