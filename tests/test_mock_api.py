import json
import unittest

from fastapi import BackgroundTasks, Request

from src.api.mock_app import (
    MOCK_TASKS,
    app,
    get_task_result,
    retry_task,
    seed_failed_task,
    stream_task_progress,
    submit_task,
)
from src.api.schemas import TaskSubmitRequest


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


class MockAPITestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        MOCK_TASKS.clear()

    def test_openapi_contains_all_contract_paths(self):
        paths = app.openapi()["paths"]

        self.assertIn("/api/v1/system/health", paths)
        self.assertIn("/api/v1/database/upload", paths)
        self.assertIn("/api/v1/task/submit", paths)
        self.assertIn("/api/v1/task/stream/{task_id}", paths)
        self.assertIn("/api/v1/task/retry/{task_id}", paths)

    async def test_mock_task_runs_from_submit_to_result(self):
        submit_response = await submit_task(
            TaskSubmitRequest(jd_text="Python", target_count=1),
            BackgroundTasks(),
            make_request("/api/v1/task/submit"),
        )
        task_id = response_body(submit_response)["data"]["task_id"]

        stream_response = await stream_task_progress(
            task_id,
            make_request(f"/api/v1/task/stream/{task_id}"),
        )
        events = [event async for event in stream_response.body_iterator]
        result_response = await get_task_result(
            task_id,
            make_request(f"/api/v1/task/result/{task_id}"),
        )
        result = response_body(result_response)

        self.assertTrue(any("event: heartbeat" in event for event in events))
        self.assertTrue(any("event: completed" in event for event in events))
        self.assertEqual(result_response.status_code, 200)
        self.assertEqual(result["data"]["summary"]["succeeded_count"], 1)
        self.assertEqual(len(result["data"]["top_candidates"]), 1)

    async def test_seeded_failed_task_can_be_retried(self):
        failed_task_id = seed_failed_task()

        response = await retry_task(
            failed_task_id,
            BackgroundTasks(),
            make_request(f"/api/v1/task/retry/{failed_task_id}"),
        )
        body = response_body(response)

        self.assertEqual(response.status_code, 202)
        self.assertEqual(body["data"]["retry_of"], failed_task_id)
        self.assertNotEqual(body["data"]["task_id"], failed_task_id)

    async def test_seeded_failed_task_streams_failed_terminal_event(self):
        failed_task_id = seed_failed_task()

        stream_response = await stream_task_progress(
            failed_task_id,
            make_request(f"/api/v1/task/stream/{failed_task_id}"),
        )
        events = [event async for event in stream_response.body_iterator]

        self.assertEqual(len(events), 1)
        self.assertIn("event: failed", events[0])
        self.assertNotIn("event: completed", events[0])
        self.assertIn('"retryable":true', events[0])
        self.assertEqual(MOCK_TASKS[failed_task_id]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
