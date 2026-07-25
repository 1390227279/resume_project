import importlib
import json
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import BackgroundTasks, Request

from src.api.schemas import TaskSubmitRequest


def fake_module(name: str, **attributes):
    module = types.ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    return module


class FakeModelServiceError(RuntimeError):
    def __init__(
        self,
        message: str,
        error_type: str = "MODEL_SERVICE_UNAVAILABLE",
        retryable: bool = True,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable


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


def make_disconnected_request(path: str) -> Request:
    async def receive():
        return {"type": "http.disconnect"}

    request = make_request(path)
    request._receive = receive
    return request


def response_body(response) -> dict:
    return json.loads(response.body.decode("utf-8"))


def parsed_resume() -> dict:
    return {
        "basics": {"name": "候选人"},
        "education": [],
        "work": [],
        "skills": [],
    }


def ai_evaluation(score: int = 80) -> dict:
    return {
        "overall_score": score,
        "radar_dimensions": {
            "technical": score,
            "experience": score,
            "education": score,
            "communication": score,
            "leadership": score,
            "stability": score,
        },
        "pros": [],
        "cons": [],
        "advice": "",
    }


def extraction_item(resume_id: str) -> dict:
    return {
        "resume_id": resume_id,
        "source_filename": f"{resume_id}.pdf",
        "raw_text": "resume text",
        "parsed_resume": None,
        "parse_source": "qwen_fallback",
    }


class GatewayContractTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        gateway.ACTIVE_TASKS.clear()
        gateway.ACTIVE_BATCHES.clear()
        gateway.RESUME_SOURCE_FILENAMES.clear()
        gateway.OCR_BYPASS_RESUME_IDS.clear()

    def prepare_pipeline(self, resume_ids: list[str]):
        tensor = Mock()
        tensor.cpu.return_value.numpy.return_value = "jd-vector"
        gateway.S1Engine.vectorizer = Mock()
        gateway.S1Engine.vectorizer.encode.return_value = tensor
        gateway.S1Engine.faiss_engine = Mock()
        gateway.S1Engine.faiss_engine.doc_ids = list(resume_ids)
        gateway.S1Engine.faiss_engine.search.return_value = [
            {"resume_id": resume_id, "score": 1.0}
            for resume_id in resume_ids
        ]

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

    async def test_sse_has_streaming_headers_and_stops_after_disconnect(self):
        gateway.ACTIVE_TASKS["TASK_TEST"] = {
            "status": "running",
            "stage": 1,
            "progress": 10,
            "msg": "recall",
            "is_done": False,
            "event_sequence": 0,
        }

        response = await gateway.stream_task_progress(
            "TASK_TEST",
            make_disconnected_request("/api/v1/task/stream/TASK_TEST"),
        )
        events = [event async for event in response.body_iterator]

        self.assertEqual(response.headers["cache-control"], "no-cache")
        self.assertEqual(response.headers["x-accel-buffering"], "no")
        self.assertEqual(events, [])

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
        gateway.S1Engine.faiss_engine.doc_ids = ["RESUME_TEST.pdf"]
        gateway.RESUME_SOURCE_FILENAMES["RESUME_TEST.pdf"] = "candidate.pdf"
        saved_upload = SimpleNamespace(
            path="internal/path.pdf",
            internal_filename="RESUME_TEST.pdf",
            source_filename="candidate.pdf",
        )

        with patch.object(gateway, "save_source_filename_map") as save_mapping:
            await gateway.process_upload_batch(batch_id, [saved_upload])
        batch = gateway.ACTIVE_BATCHES[batch_id]

        self.assertEqual(batch["status"], "succeeded")
        self.assertEqual(batch["processed"], 1)
        self.assertEqual(batch["succeeded"], 1)
        self.assertEqual(batch["failed"], 0)
        save_mapping.assert_called_once()

        response = await gateway.get_batch_status(
            batch_id,
            make_request(f"/api/v1/database/batch/{batch_id}"),
        )
        body = response_body(response)
        self.assertEqual(body["data"]["status"], "succeeded")
        self.assertEqual(body["data"]["total"], 1)

    async def test_scanned_pdf_bypasses_stage_one_without_failing_upload(self):
        batch_id = "BATCH_SCAN"
        gateway.ACTIVE_BATCHES[batch_id] = {
            "status": "queued",
            "total": 1,
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "bypassed": 0,
            "errors": [],
        }
        gateway.S1Engine.extractor = Mock()
        gateway.S1Engine.extractor.extract_text.return_value = ""
        gateway.S1Engine.faiss_engine = Mock()
        gateway.S1Engine.faiss_engine.doc_ids = []
        gateway.RESUME_SOURCE_FILENAMES["RESUME_SCAN.pdf"] = "scan.pdf"
        saved_upload = SimpleNamespace(
            path="internal/scan.pdf",
            internal_filename="RESUME_SCAN.pdf",
            source_filename="scan.pdf",
        )

        with (
            patch.object(gateway, "save_ocr_bypass_ids") as save_bypass,
            patch.object(gateway, "save_source_filename_map") as save_mapping,
        ):
            await gateway.process_upload_batch(batch_id, [saved_upload])

        batch = gateway.ACTIVE_BATCHES[batch_id]
        self.assertEqual(batch["status"], "succeeded")
        self.assertEqual(batch["succeeded"], 1)
        self.assertEqual(batch["failed"], 0)
        self.assertEqual(batch["bypassed"], 1)
        self.assertIn("RESUME_SCAN.pdf", gateway.OCR_BYPASS_RESUME_IDS)
        save_bypass.assert_called_once()
        save_mapping.assert_called_once()

    async def test_ocr_bypass_candidate_enters_stage_two_without_faiss_result(self):
        gateway.S1Engine.vectorizer = Mock()
        gateway.S1Engine.faiss_engine = Mock()
        gateway.S1Engine.faiss_engine.doc_ids = []
        gateway.OCR_BYPASS_RESUME_IDS.add("RESUME_SCAN.pdf")
        gateway.RESUME_SOURCE_FILENAMES["RESUME_SCAN.pdf"] = "scan.pdf"
        gateway.AIModelClient.call_decision_service = AsyncMock(
            return_value={
                "parsed_resume": parsed_resume(),
                "ai_evaluation": ai_evaluation(),
            }
        )
        task_id, task = gateway.create_task_record("Python", 1)

        with (
            patch.object(gateway.os.path, "isfile", return_value=True),
            patch.object(
                gateway,
                "extract_recalled_resume",
                AsyncMock(return_value=extraction_item("RESUME_SCAN.pdf")),
            ) as extractor,
        ):
            await gateway.pipeline_worker(task_id, "Python", 1)

        self.assertEqual(task["status"], "succeeded")
        self.assertEqual(task["pool_stats"]["ocr_bypass_count"], 1)
        extractor.assert_awaited_once_with("RESUME_SCAN.pdf")
        gateway.S1Engine.vectorizer.encode.assert_not_called()

    async def test_ocr_failure_is_isolated_when_another_candidate_succeeds(self):
        resume_ids = ["RESUME_OK", "RESUME_MISSING"]
        self.prepare_pipeline(resume_ids)
        gateway.AIModelClient.call_decision_service = AsyncMock(
            return_value={
                "parsed_resume": parsed_resume(),
                "ai_evaluation": ai_evaluation(),
            }
        )
        task_id, task = gateway.create_task_record("Python", 2)

        extractor = AsyncMock(
            side_effect=[
                extraction_item("RESUME_OK"),
                FileNotFoundError("D:/private/resume.pdf"),
            ]
        )
        with patch.object(gateway, "extract_recalled_resume", extractor):
            await gateway.pipeline_worker(task_id, "Python", 2)

        self.assertEqual(task["status"], "succeeded")
        self.assertEqual(task["candidate_summary"]["succeeded_count"], 1)
        self.assertEqual(task["candidate_summary"]["failed_count"], 1)
        self.assertEqual(len(task["results"]), 1)
        self.assertNotIn(
            "private",
            task["candidate_errors"][0]["error"]["message"],
        )

        response = await gateway.get_task_result(
            task_id,
            make_request(f"/api/v1/task/result/{task_id}"),
        )
        body = response_body(response)
        self.assertEqual(body["data"]["summary"]["failed_count"], 1)
        self.assertEqual(len(body["data"]["errors"]), 1)

    async def test_decision_failure_is_isolated(self):
        resume_ids = ["RESUME_OK", "RESUME_FAILED"]
        self.prepare_pipeline(resume_ids)
        gateway.AIModelClient.call_decision_service = AsyncMock(
            side_effect=[
                {
                    "parsed_resume": parsed_resume(),
                    "ai_evaluation": ai_evaluation(),
                },
                FakeModelServiceError("private upstream detail"),
            ]
        )
        task_id, task = gateway.create_task_record("Python", 2)

        with patch.object(
            gateway,
            "extract_recalled_resume",
            AsyncMock(side_effect=[extraction_item(value) for value in resume_ids]),
        ):
            await gateway.pipeline_worker(task_id, "Python", 2)

        self.assertEqual(task["status"], "succeeded")
        self.assertEqual(task["candidate_summary"]["succeeded_count"], 1)
        self.assertEqual(task["candidate_summary"]["failed_count"], 1)
        self.assertEqual(
            task["candidate_errors"][0]["error"]["type"],
            "MODEL_SERVICE_UNAVAILABLE",
        )

    async def test_all_candidate_failures_keep_failed_terminal_state(self):
        self.prepare_pipeline(["RESUME_FAILED"])
        task_id, task = gateway.create_task_record("Python", 1)

        with patch.object(
            gateway,
            "extract_recalled_resume",
            AsyncMock(side_effect=FakeModelServiceError("private detail")),
        ):
            await gateway.pipeline_worker(task_id, "Python", 1)

        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["progress"], 70)
        self.assertTrue(task["error"]["retryable"])
        self.assertEqual(task["candidate_summary"]["failed_count"], 1)

        response = await gateway.get_task_status(
            task_id,
            make_request(f"/api/v1/task/{task_id}"),
        )
        body = response_body(response)
        self.assertEqual(body["data"]["summary"]["failed_count"], 1)
        self.assertEqual(len(body["data"]["errors"]), 1)

    async def test_all_decision_failures_stop_at_ninety_nine_percent(self):
        self.prepare_pipeline(["RESUME_FAILED"])
        gateway.AIModelClient.call_decision_service = AsyncMock(
            side_effect=FakeModelServiceError("private upstream detail")
        )
        task_id, task = gateway.create_task_record("Python", 1)

        with patch.object(
            gateway,
            "extract_recalled_resume",
            AsyncMock(return_value=extraction_item("RESUME_FAILED")),
        ):
            await gateway.pipeline_worker(task_id, "Python", 1)

        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["progress"], 99)
        self.assertTrue(task["error"]["retryable"])
        self.assertEqual(task["candidate_summary"]["failed_count"], 1)


if __name__ == "__main__":
    unittest.main()
