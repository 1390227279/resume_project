import importlib
import asyncio
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import BackgroundTasks, Request

from src.api.schemas import TaskSubmitRequest


TEST_SESSION_ID = f"SESSION_{'A' * 32}"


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
        AIModelClient=Mock(call_vision_service=AsyncMock()),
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


def make_request(path: str, session_id: str = TEST_SESSION_ID) -> Request:
    headers = (
        [(b"x-resume-session-id", session_id.encode("ascii"))]
        if session_id
        else []
    )
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "headers": headers,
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
        "projects": [],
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
        self.persist_patcher = patch.object(
            gateway,
            "persist_runtime_state",
        )
        self.persist_patcher.start()
        self.addCleanup(self.persist_patcher.stop)
        self.persist_session_patcher = patch.object(
            gateway,
            "persist_session_state",
        )
        self.persist_session_patcher.start()
        self.addCleanup(self.persist_session_patcher.stop)
        gateway.ACTIVE_TASKS.clear()
        gateway.ACTIVE_BATCHES.clear()
        gateway.ACTIVE_PIPELINE_TASKS.clear()
        gateway.ACTIVE_SESSIONS.clear()
        gateway.ACTIVE_SESSIONS[TEST_SESSION_ID] = {
            "created_at": 1.0,
            "last_seen": 1.0,
            "cleanup_after": None,
        }
        gateway.RESUME_SOURCE_FILENAMES.clear()
        gateway.OCR_BYPASS_RESUME_IDS.clear()
        gateway.RESUME_FILE_HASHES.clear()
        gateway.RESUME_SESSION_OWNERS.clear()
        gateway.PENDING_UPLOAD_HASHES.clear()

    def prepare_pipeline(self, resume_ids: list[str]):
        tensor = Mock()
        tensor.cpu.return_value.numpy.return_value = "jd-vector"
        gateway.S1Engine.vectorizer = Mock()
        gateway.S1Engine.vectorizer.encode.return_value = tensor
        gateway.S1Engine.faiss_engine = Mock()
        gateway.S1Engine.faiss_engine.doc_ids = list(resume_ids)
        gateway.RESUME_SESSION_OWNERS.update(
            {
                resume_id: TEST_SESSION_ID
                for resume_id in resume_ids
            }
        )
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
        self.assertEqual(body["data"]["max_files_per_batch"], 100)
        self.assertEqual(body["data"]["upload_contract_version"], 2)
        self.assertEqual(body["data"]["task_timeout_seconds"], 14400)
        self.assertEqual(body["data"]["max_concurrent_tasks"], 1)
        self.assertEqual(body["data"]["max_queued_tasks"], 10)
        self.assertEqual(body["data"]["session_ttl_seconds"], 1800)

    async def test_session_release_is_cancelled_by_heartbeat(self):
        response = await gateway.release_browser_session(
            TEST_SESSION_ID,
            make_request(f"/api/v1/session/{TEST_SESSION_ID}/release"),
        )
        self.assertEqual(response.status_code, 202)
        self.assertIsNotNone(
            gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["cleanup_after"]
        )

        response = await gateway.heartbeat_browser_session(
            TEST_SESSION_ID,
            make_request(f"/api/v1/session/{TEST_SESSION_ID}/heartbeat"),
        )
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(
            gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["cleanup_after"]
        )

    async def test_task_is_hidden_from_another_session(self):
        other_session_id = f"SESSION_{'B' * 32}"
        gateway.ACTIVE_SESSIONS[other_session_id] = {
            "created_at": 1.0,
            "last_seen": 1.0,
            "cleanup_after": None,
        }
        task_id, _ = gateway.create_task_record(
            "Python",
            1,
            session_id=TEST_SESSION_ID,
        )

        response = await gateway.get_task_status(
            task_id,
            make_request(
                f"/api/v1/task/{task_id}",
                session_id=other_session_id,
            ),
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response_body(response)["error"]["type"],
            "TASK_NOT_FOUND",
        )

    async def test_session_cleanup_removes_owned_data_only(self):
        other_session_id = f"SESSION_{'B' * 32}"
        gateway.ACTIVE_SESSIONS[other_session_id] = {
            "created_at": 1.0,
            "last_seen": 1.0,
            "cleanup_after": None,
        }
        owned_resume = "RESUME_OWNED.pdf"
        other_resume = "RESUME_OTHER.pdf"
        gateway.S1Engine.faiss_engine = Mock()
        gateway.S1Engine.faiss_engine.doc_ids = [
            owned_resume,
            other_resume,
        ]
        gateway.RESUME_SESSION_OWNERS.update(
            {
                owned_resume: TEST_SESSION_ID,
                other_resume: other_session_id,
            }
        )
        gateway.RESUME_SOURCE_FILENAMES.update(
            {
                owned_resume: "owned.pdf",
                other_resume: "other.pdf",
            }
        )
        gateway.RESUME_FILE_HASHES.update(
            {
                owned_resume: "a" * 64,
                other_resume: "b" * 64,
            }
        )
        task_id, _ = gateway.create_task_record(
            "Python",
            1,
            session_id=TEST_SESSION_ID,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            owned_path = os.path.join(temp_dir, owned_resume)
            other_path = os.path.join(temp_dir, other_resume)
            for path in (owned_path, other_path):
                with open(path, "wb") as pdf_file:
                    pdf_file.write(b"%PDF-test")
            with (
                patch.object(gateway, "RAW_RESUME_DIR", temp_dir),
                patch.object(gateway, "save_ocr_bypass_ids"),
                patch.object(gateway, "save_source_filename_map"),
                patch.object(gateway, "save_resume_hashes"),
            ):
                cleaned = await gateway.cleanup_session(TEST_SESSION_ID)

            self.assertTrue(cleaned)
            self.assertFalse(os.path.exists(owned_path))
            self.assertTrue(os.path.exists(other_path))
            self.assertNotIn(TEST_SESSION_ID, gateway.ACTIVE_SESSIONS)
            self.assertIn(other_session_id, gateway.ACTIVE_SESSIONS)
            self.assertNotIn(task_id, gateway.ACTIVE_TASKS)
            self.assertNotIn(owned_resume, gateway.RESUME_SESSION_OWNERS)
            self.assertEqual(
                gateway.RESUME_SESSION_OWNERS[other_resume],
                other_session_id,
            )
            gateway.S1Engine.faiss_engine.remove_documents.assert_called_once_with(
                [owned_resume]
            )

    async def test_queued_task_can_be_cancelled(self):
        task_id, task = gateway.create_task_record(
            "Python",
            1,
            session_id=TEST_SESSION_ID,
        )

        response = await gateway.cancel_task(
            task_id,
            make_request(f"/api/v1/task/{task_id}/cancel"),
        )
        body = response_body(response)

        self.assertEqual(response.status_code, 202)
        self.assertEqual(body["data"]["status"], "cancelled")
        self.assertEqual(task["status"], "cancelled")
        self.assertTrue(task["is_done"])
        self.assertEqual(task["error"]["type"], "TASK_CANCELLED")

    async def test_task_queue_rejects_excess_submission(self):
        for index in range(
            gateway.MAX_CONCURRENT_TASKS + gateway.MAX_QUEUED_TASKS
        ):
            gateway.ACTIVE_TASKS[f"TASK_FULL_{index}"] = {
                "status": "queued",
                "is_done": False,
                "session_id": "OTHER_SESSION",
            }

        response = await gateway.submit_task(
            TaskSubmitRequest(jd_text="Python", target_count=1),
            BackgroundTasks(),
            make_request("/api/v1/task/submit"),
        )
        body = response_body(response)

        self.assertEqual(response.status_code, 429)
        self.assertEqual(body["error"]["type"], "TASK_QUEUE_FULL")

    async def test_controlled_worker_marks_total_timeout(self):
        task_id, task = gateway.create_task_record(
            "Python",
            1,
            session_id=TEST_SESSION_ID,
        )

        async def slow_worker(*_args):
            await asyncio.sleep(0.05)

        with (
            patch.object(gateway, "TASK_TIMEOUT_SECONDS", 0.01),
            patch.object(gateway, "pipeline_worker", slow_worker),
            patch.object(gateway.VRAMMonitor, "check_and_clean"),
        ):
            await gateway.run_pipeline_controlled(task_id, "Python", 1)

        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["error"]["type"], "MODEL_TIMEOUT")
        self.assertTrue(task["error"]["retryable"])

    async def test_restart_marks_unfinished_task_and_batch_as_failed(self):
        restored_tasks = {
            "TASK_RUNNING": {
                "status": "running",
                "is_done": False,
            }
        }
        restored_batches = {
            "BATCH_RUNNING": {
                "status": "queued",
                "total": 2,
                "succeeded": 0,
                "failed": 0,
                "errors": [],
            }
        }

        with patch.object(
            gateway,
            "load_runtime_state",
            return_value=(restored_tasks, restored_batches),
        ):
            gateway._restore_runtime_state()

        task = gateway.ACTIVE_TASKS["TASK_RUNNING"]
        batch = gateway.ACTIVE_BATCHES["BATCH_RUNNING"]
        self.assertEqual(task["status"], "failed")
        self.assertTrue(task["is_done"])
        self.assertEqual(task["error"]["type"], "TASK_INTERRUPTED")
        self.assertTrue(task["error"]["retryable"])
        self.assertEqual(batch["status"], "failed")
        self.assertEqual(batch["failed"], 2)
        self.assertEqual(
            batch["errors"][-1]["reason"],
            "SERVICE_RESTARTED",
        )

    async def test_unexpected_upload_batch_error_cleans_saved_file(self):
        gateway.S1Engine.faiss_engine = Mock()
        gateway.S1Engine.faiss_engine.doc_ids = []
        batch_id = "BATCH_CRASH"
        gateway.ACTIVE_BATCHES[batch_id] = {
            "status": "queued",
            "session_id": TEST_SESSION_ID,
            "total": 1,
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "bypassed": 0,
            "errors": [],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            resume_id = "RESUME_CRASH.pdf"
            resume_path = os.path.join(temp_dir, resume_id)
            with open(resume_path, "wb") as pdf_file:
                pdf_file.write(b"%PDF-crash")
            saved_upload = SimpleNamespace(
                internal_filename=resume_id,
                source_filename="crash.pdf",
                path=resume_path,
                sha256=hashlib.sha256(b"%PDF-crash").hexdigest(),
            )
            gateway.RESUME_SOURCE_FILENAMES[resume_id] = "crash.pdf"
            gateway.RESUME_FILE_HASHES[resume_id] = saved_upload.sha256
            gateway.PENDING_UPLOAD_HASHES[
                (TEST_SESSION_ID, saved_upload.sha256)
            ] = resume_id

            with (
                patch.object(
                    gateway,
                    "_process_upload_batch_sync",
                    side_effect=RuntimeError("crash"),
                ),
                patch.object(gateway, "save_ocr_bypass_ids"),
                patch.object(gateway, "save_source_filename_map"),
                patch.object(gateway, "save_resume_hashes"),
            ):
                await gateway.process_upload_batch(
                    batch_id,
                    [saved_upload],
                )

            self.assertFalse(os.path.exists(resume_path))
            self.assertNotIn(resume_id, gateway.RESUME_SOURCE_FILENAMES)
            self.assertNotIn(resume_id, gateway.RESUME_FILE_HASHES)
            self.assertNotIn(
                (TEST_SESSION_ID, saved_upload.sha256),
                gateway.PENDING_UPLOAD_HASHES,
            )
            batch = gateway.ACTIVE_BATCHES[batch_id]
            self.assertEqual(batch["status"], "failed")
            self.assertEqual(batch["failed"], 1)
            self.assertEqual(
                batch["errors"][0]["reason"],
                "BATCH_PROCESSING_FAILED",
            )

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
            "session_id": TEST_SESSION_ID,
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
            "session_id": TEST_SESSION_ID,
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
        source_id, source_task = gateway.create_task_record(
            "Python",
            1,
            session_id=TEST_SESSION_ID,
        )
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
        source_id, source_task = gateway.create_task_record(
            "Python",
            1,
            session_id=TEST_SESSION_ID,
        )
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
            "session_id": TEST_SESSION_ID,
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
            "session_id": TEST_SESSION_ID,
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

    async def test_failed_indexing_removes_saved_pdf(self):
        batch_id = "BATCH_FAILED"
        gateway.ACTIVE_BATCHES[batch_id] = {
            "status": "queued",
            "session_id": TEST_SESSION_ID,
            "total": 1,
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "bypassed": 0,
            "errors": [],
        }
        gateway.S1Engine.extractor = Mock()
        gateway.S1Engine.extractor.extract_text.return_value = (
            "valid resume text " * 3
        )
        gateway.S1Engine.vectorizer = Mock()
        gateway.S1Engine.vectorizer.encode_resumes.side_effect = RuntimeError(
            "synthetic failure"
        )
        gateway.S1Engine.faiss_engine = Mock()
        gateway.S1Engine.faiss_engine.doc_ids = []

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "RESUME_FAILED.pdf")
            with open(path, "wb") as pdf_file:
                pdf_file.write(b"%PDF-synthetic")
            saved_upload = SimpleNamespace(
                path=path,
                internal_filename="RESUME_FAILED.pdf",
                source_filename="failed.pdf",
                sha256=hashlib.sha256(b"%PDF-synthetic").hexdigest(),
            )
            gateway.RESUME_SOURCE_FILENAMES[
                saved_upload.internal_filename
            ] = saved_upload.source_filename

            with (
                patch.object(gateway, "save_ocr_bypass_ids"),
                patch.object(gateway, "save_source_filename_map"),
                patch.object(gateway, "save_resume_hashes"),
            ):
                await gateway.process_upload_batch(
                    batch_id,
                    [saved_upload],
                )

            self.assertFalse(os.path.exists(path))
            self.assertEqual(
                gateway.ACTIVE_BATCHES[batch_id]["status"],
                "failed",
            )
            self.assertEqual(
                gateway.ACTIVE_BATCHES[batch_id]["failed"],
                1,
            )

    async def test_duplicate_pdf_content_is_rejected_and_removed(self):
        import fitz
        with fitz.open() as doc:
            doc.new_page()
            content = doc.tobytes()
        digest = hashlib.sha256(content).hexdigest()
        gateway.RESUME_FILE_HASHES["RESUME_EXISTING.pdf"] = digest
        gateway.RESUME_SESSION_OWNERS[
            "RESUME_EXISTING.pdf"
        ] = TEST_SESSION_ID

        class FakeUpload:
            filename = "duplicate.pdf"
            content_type = "application/pdf"

            def __init__(self):
                self.offset = 0

            async def read(self, size=-1):
                if size < 0:
                    size = len(content) - self.offset
                chunk = content[self.offset:self.offset + size]
                self.offset += len(chunk)
                return chunk

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.object(gateway, "RAW_RESUME_DIR", temp_dir),
        ):
            gateway.S1Engine.faiss_engine.doc_ids = ["RESUME_EXISTING.pdf"]
            background = BackgroundTasks()
            response = await gateway.upload_database(
                make_request("/api/v1/database/upload"),
                background,
                [FakeUpload()],
            )
            self.assertEqual(response.status_code, 202)
            await background()
            batch = gateway.ACTIVE_BATCHES[response_body(response)["data"]["batch_id"]]
            self.assertEqual(batch["status"], "succeeded")
            self.assertEqual(
                batch["duplicates"][0]["reason"],
                "DUPLICATE_CONTENT",
            )
            self.assertEqual(os.listdir(temp_dir), [])

    async def test_delete_resume_removes_file_and_all_metadata(self):
        resume_id = "RESUME_DELETE.pdf"
        digest = hashlib.sha256(b"%PDF-delete").hexdigest()
        gateway.S1Engine.faiss_engine = Mock()
        gateway.S1Engine.faiss_engine.doc_ids = [resume_id]
        gateway.S1Engine.faiss_engine.remove_documents.return_value = 2
        gateway.RESUME_SOURCE_FILENAMES[resume_id] = "candidate.pdf"
        gateway.RESUME_FILE_HASHES[resume_id] = digest
        gateway.RESUME_SESSION_OWNERS[resume_id] = TEST_SESSION_ID

        with tempfile.TemporaryDirectory() as temp_dir:
            resume_path = os.path.join(temp_dir, resume_id)
            with open(resume_path, "wb") as pdf_file:
                pdf_file.write(b"%PDF-delete")

            with (
                patch.object(gateway, "RAW_RESUME_DIR", temp_dir),
                patch.object(gateway, "save_ocr_bypass_ids"),
                patch.object(gateway, "save_source_filename_map"),
                patch.object(gateway, "save_resume_hashes"),
            ):
                response = await gateway.delete_database_resume(
                    resume_id,
                    make_request(
                        f"/api/v1/database/resume/{resume_id}"
                    ),
                )

            body = response_body(response)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(body["data"]["removed_vectors"], 2)
            self.assertFalse(os.path.exists(resume_path))
            self.assertNotIn(resume_id, gateway.RESUME_SOURCE_FILENAMES)
            self.assertNotIn(resume_id, gateway.RESUME_FILE_HASHES)
            gateway.S1Engine.faiss_engine.remove_documents.assert_called_once_with(
                [resume_id]
            )

    async def test_ocr_bypass_candidate_enters_stage_two_without_faiss_result(self):
        gateway.S1Engine.vectorizer = Mock()
        gateway.S1Engine.faiss_engine = Mock()
        gateway.S1Engine.faiss_engine.doc_ids = []
        gateway.OCR_BYPASS_RESUME_IDS.add("RESUME_SCAN.pdf")
        gateway.RESUME_SOURCE_FILENAMES["RESUME_SCAN.pdf"] = "scan.pdf"
        gateway.RESUME_SESSION_OWNERS[
            "RESUME_SCAN.pdf"
        ] = TEST_SESSION_ID
        gateway.AIModelClient.call_decision_service = AsyncMock(
            return_value={
                "parsed_resume": parsed_resume(),
                "ai_evaluation": ai_evaluation(),
            }
        )
        task_id, task = gateway.create_task_record(
            "Python",
            1,
            session_id=TEST_SESSION_ID,
        )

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
        task_id, task = gateway.create_task_record(
            "Python",
            2,
            session_id=TEST_SESSION_ID,
        )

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
        task_id, task = gateway.create_task_record(
            "Python",
            2,
            session_id=TEST_SESSION_ID,
        )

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
        task_id, task = gateway.create_task_record(
            "Python",
            1,
            session_id=TEST_SESSION_ID,
        )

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
        task_id, task = gateway.create_task_record(
            "Python",
            1,
            session_id=TEST_SESSION_ID,
        )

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


class IntegrationGatewayTests(GatewayContractTestCase):
    async def test_extraction_reused_without_repeating_ocr(self):
        rid = "RESUME_CACHE.pdf"
        gateway.EXTRACTION_CACHE.clear()
        gateway.RESUME_SESSION_OWNERS[rid] = TEST_SESSION_ID
        gateway.RESUME_FILE_HASHES[rid] = "synthetic-content"
        gateway.S1Engine.extractor = Mock()
        gateway.S1Engine.extractor.extract_text.return_value = "Visible native resume text"
        extraction = gateway.S2ExtractionResult(parse_source="deepseek_direct_json",parsed_resume=parsed_resume())
        with patch.object(gateway,"render_document"), patch.object(gateway.AIModelClient,"call_vision_service",AsyncMock(return_value=extraction)) as vision:
            first = await gateway.extract_recalled_resume(rid)
            second = await gateway.extract_recalled_resume(rid)
        self.assertEqual(first["parsed_resume"],second["parsed_resume"])
        self.assertEqual(vision.await_count,1)
        gateway.EXTRACTION_CACHE.clear()

    async def test_full_recall_and_final_slice(self):
        self.prepare_pipeline([f"R{i}" for i in range(40)])
        for i in range(5):
            rid = f"SCAN{i}"
            gateway.OCR_BYPASS_RESUME_IDS.add(rid)
            gateway.RESUME_SESSION_OWNERS[rid] = TEST_SESSION_ID
        task_id, task = gateway.create_task_record("Engineer", 5, session_id=TEST_SESSION_ID)
        gateway.RESUME_SESSION_OWNERS["NEW_AFTER_SUBMISSION"] = TEST_SESSION_ID
        async def extract(rid): return extraction_item(rid)
        gateway.AIModelClient.call_decision_service = AsyncMock(return_value={
            "parsed_resume":parsed_resume(), "ai_evaluation":ai_evaluation()})
        with patch.object(gateway.os.path,"isfile",return_value=True), patch.object(gateway,"extract_recalled_resume",AsyncMock(side_effect=extract)) as extractor:
            await gateway.pipeline_worker(task_id,"Engineer",5)
        self.assertEqual(task["status"],"succeeded")
        self.assertEqual(extractor.await_count,30)
        self.assertEqual(len(task["results"]),5)
        self.assertEqual(task["candidate_summary"]["scored_count"],30)
        self.assertEqual(task["candidate_summary"]["initial_count"],45)
        self.assertNotIn("NEW_AFTER_SUBMISSION", [call.args[0] for call in extractor.await_args_list])
        self.assertEqual([x["rank"] for x in task["results"]],[1]*5)

    async def test_duplicate_session_submission(self):
        gateway.create_task_record("Engineer",5,session_id=TEST_SESSION_ID)
        response = await gateway.submit_task(TaskSubmitRequest(jd_text="Engineer"),BackgroundTasks(),make_request("/api/v1/task/submit"))
        self.assertEqual(response.status_code,409)

    async def test_original_pdf_requires_session_ownership(self):
        rid = "RESUME_INTEGRATION.pdf"
        gateway.RESUME_SESSION_OWNERS[rid] = TEST_SESSION_ID
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory,rid)
            with open(path,"wb") as stream: stream.write(b"%PDF-1.4")
            with patch.object(gateway,"RAW_RESUME_DIR",directory):
                response = await gateway.view_original_pdf(rid,make_request("/pdf"))
                self.assertEqual(response.path,path)
                self.assertEqual(response.headers["cache-control"],"no-store")
                with self.assertRaises(gateway.HTTPException):
                    await gateway.view_original_pdf(rid,make_request("/pdf",session_id=""))

    async def test_expiry_finishes_current_call_before_stopping(self):
        self.prepare_pipeline(["R0","R1"])
        task_id, task = gateway.create_task_record("Engineer",5,session_id=TEST_SESSION_ID)
        async def extract(rid):
            task["stop_requested"] = True
            return extraction_item(rid)
        with patch.object(gateway,"extract_recalled_resume",AsyncMock(side_effect=extract)) as extractor:
            await gateway.run_pipeline_controlled(task_id,"Engineer",5)
        self.assertEqual(task["status"],"cancelled")
        self.assertEqual(extractor.await_count,1)

if __name__ == "__main__":
    unittest.main()
