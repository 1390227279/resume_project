import unittest

from src.api.candidate_processing import (
    aggregate_candidate_error,
    build_candidate_failure,
    candidate_summary,
    scaled_progress,
)


class RetryableModelError(RuntimeError):
    error_type = "MODEL_TIMEOUT"
    retryable = True


class CandidateProcessingTestCase(unittest.TestCase):
    def test_generic_failure_does_not_expose_exception_value(self):
        failure = build_candidate_failure(
            "RESUME_TEST",
            "candidate.pdf",
            "ocr",
            RuntimeError("D:/private/resume.pdf contains private text"),
        )

        self.assertEqual(
            failure["error"]["type"],
            "CANDIDATE_PROCESSING_FAILED",
        )
        self.assertNotIn("private", failure["error"]["message"])
        self.assertFalse(failure["error"]["retryable"])

    def test_model_failure_keeps_standard_retryability(self):
        failure = build_candidate_failure(
            "RESUME_TEST",
            "candidate.pdf",
            "decision",
            RetryableModelError("private upstream detail"),
        )

        self.assertEqual(failure["error"]["type"], "MODEL_TIMEOUT")
        self.assertEqual(failure["error"]["message"], "模型服务请求超时")
        self.assertTrue(failure["error"]["retryable"])

    def test_summary_and_aggregate_error_use_candidate_results(self):
        failure = build_candidate_failure(
            "RESUME_TEST",
            "candidate.pdf",
            "decision",
            RetryableModelError("timeout"),
        )

        summary = candidate_summary(2, 1, [failure])
        aggregate = aggregate_candidate_error([failure])

        self.assertEqual(
            summary,
            {"recalled_count": 2, "succeeded_count": 1, "failed_count": 1},
        )
        self.assertEqual(aggregate["type"], "MODEL_TIMEOUT")
        self.assertTrue(aggregate["retryable"])

    def test_pipeline_progress_ranges_do_not_go_backwards(self):
        progress_values = [10, 25]
        progress_values.extend(scaled_progress(25, 45, value, 2) for value in (1, 2))
        progress_values.extend(scaled_progress(70, 29, value, 2) for value in (1, 2))
        progress_values.append(100)

        self.assertEqual(progress_values, sorted(progress_values))
        self.assertEqual(progress_values[-2], 99)
        self.assertEqual(progress_values[-1], 100)


if __name__ == "__main__":
    unittest.main()
