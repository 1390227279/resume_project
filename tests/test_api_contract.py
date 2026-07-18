import json
import unittest

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from src.api.api_contract import (
    REQUEST_ID_HEADER,
    api_response,
    error_response,
    validation_error_response,
)
from src.api.schemas import TaskSubmitRequest


def make_request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/test",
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


class APIContractTestCase(unittest.TestCase):
    def test_blank_job_description_is_rejected(self):
        with self.assertRaises(ValidationError):
            TaskSubmitRequest(jd_text="   ", target_count=1)

    def test_success_response_has_matching_status_and_request_id(self):
        response = api_response(make_request(), 202, "任务已创建", {"status": "queued"})
        body = response_body(response)

        self.assertEqual(response.status_code, 202)
        self.assertEqual(body["code"], 202)
        self.assertEqual(body["data"], {"status": "queued"})
        self.assertTrue(body["request_id"].startswith("REQ_"))
        self.assertEqual(response.headers[REQUEST_ID_HEADER], body["request_id"])

    def test_error_response_uses_standard_shape(self):
        response = error_response(
            make_request(),
            status_code=503,
            msg="模型服务不可用",
            error_type="MODEL_SERVICE_UNAVAILABLE",
            retryable=True,
        )
        body = response_body(response)

        self.assertEqual(response.status_code, 503)
        self.assertIsNone(body["data"])
        self.assertEqual(body["error"]["type"], "MODEL_SERVICE_UNAVAILABLE")
        self.assertTrue(body["error"]["retryable"])
        self.assertEqual(body["error"]["details"], [])

    def test_validation_response_does_not_echo_private_input(self):
        exc = RequestValidationError(
            [
                {
                    "type": "missing",
                    "loc": ("body", "jd_text"),
                    "msg": "Field required",
                    "input": {"private_resume": "secret"},
                }
            ]
        )
        response = validation_error_response(make_request(), exc)
        serialized = response.body.decode("utf-8")
        body = json.loads(serialized)

        self.assertEqual(response.status_code, 422)
        self.assertEqual(body["error"]["type"], "VALIDATION_ERROR")
        self.assertNotIn("private_resume", serialized)
        self.assertNotIn("secret", serialized)


if __name__ == "__main__":
    unittest.main()
