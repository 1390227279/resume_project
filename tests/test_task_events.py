import json
import unittest

from src.api.task_events import (
    build_heartbeat_event,
    build_progress_event,
    build_terminal_event,
    next_event_id,
)


def event_payload(event: str) -> dict:
    data_line = next(line for line in event.splitlines() if line.startswith("data: "))
    return json.loads(data_line.removeprefix("data: "))


class TaskEventsTestCase(unittest.TestCase):
    def test_event_id_is_encoded_and_monotonic(self):
        task = {}

        first_id = next_event_id(task)
        second_id = next_event_id(task)
        event = build_progress_event(
            "TASK_TEST",
            {"status": "running", "stage": 1, "progress": 10},
            event_id=first_id,
        )

        self.assertTrue(event.startswith("id: 1\nevent: progress\n"))
        self.assertEqual(second_id, 2)

    def test_heartbeat_has_timestamp_and_event_id(self):
        event = build_heartbeat_event(
            "TASK_TEST",
            "2026-07-18T12:00:00Z",
            event_id=3,
        )

        self.assertTrue(event.startswith("id: 3\nevent: heartbeat\n"))
        payload = event_payload(event)
        self.assertEqual(payload["task_id"], "TASK_TEST")
        self.assertEqual(payload["timestamp"], "2026-07-18T12:00:00Z")

    def test_progress_event_has_named_stage_and_status(self):
        event = build_progress_event(
            "TASK_TEST",
            {
                "status": "running",
                "stage": 2,
                "progress": 45,
                "msg": "OCR",
                "pool_stats": {"initial_count": 8, "survived_count": 3},
            },
        )

        self.assertTrue(event.startswith("event: progress\n"))
        payload = event_payload(event)
        self.assertEqual(payload["task_id"], "TASK_TEST")
        self.assertEqual(payload["status"], "running")
        self.assertEqual(payload["stage"], "ocr")
        self.assertEqual(payload["stage_index"], 2)
        self.assertEqual(payload["stage_total"], 3)
        self.assertEqual(payload["progress"], 45)
        self.assertEqual(
            payload["pool_stats"],
            {"initial_count": 8, "survived_count": 3},
        )

    def test_progress_event_does_not_invent_pool_statistics(self):
        event = build_progress_event(
            "TASK_TEST",
            {"status": "running", "stage": 1, "progress": 10},
        )

        self.assertNotIn("pool_stats", event_payload(event))

    def test_failed_terminal_event_preserves_failure(self):
        error = {
            "type": "MODEL_SERVICE_UNAVAILABLE",
            "message": "决策模型服务不可用",
            "retryable": True,
        }
        event = build_terminal_event(
            "TASK_TEST",
            {
                "status": "failed",
                "stage": 3,
                "progress": 45,
                "error": error,
            },
        )

        self.assertTrue(event.startswith("event: failed\n"))
        payload = event_payload(event)
        self.assertEqual(payload["status"], "failed")
        self.assertEqual(payload["stage"], "decision")
        self.assertEqual(payload["progress"], 45)
        self.assertEqual(payload["error"], error)

    def test_cancelled_terminal_event_preserves_cancellation(self):
        error = {
            "type": "TASK_CANCELLED",
            "message": "任务已由用户取消",
            "retryable": False,
        }
        event = build_terminal_event(
            "TASK_TEST",
            {
                "status": "cancelled",
                "stage": 2,
                "progress": 45,
                "error": error,
            },
        )

        self.assertTrue(event.startswith("event: cancelled\n"))
        payload = event_payload(event)
        self.assertEqual(payload["status"], "cancelled")
        self.assertEqual(payload["error"], error)

    def test_completed_terminal_event_is_success(self):
        summary = {
            "recalled_count": 2,
            "succeeded_count": 1,
            "failed_count": 1,
        }
        event = build_terminal_event(
            "TASK_TEST",
            {
                "status": "succeeded",
                "stage": 4,
                "progress": 100,
                "candidate_summary": summary,
            },
        )

        self.assertTrue(event.startswith("event: completed\n"))
        payload = event_payload(event)
        self.assertEqual(payload["status"], "succeeded")
        self.assertEqual(payload["progress"], 100)
        self.assertEqual(payload["result_url"], "/api/v1/task/result/TASK_TEST")
        self.assertEqual(payload["summary"], summary)


if __name__ == "__main__":
    unittest.main()
