import unittest

from src.api.candidate_processing import (
    aggregate_candidate_error,
    build_candidate_failure,
    candidate_summary,
    ocr_page_regions,
    prefer_native_pdf_text,
    scaled_progress,
)
from src.api.model_contract import S2ExtractionResult


class RetryableModelError(RuntimeError):
    error_type = "MODEL_TIMEOUT"
    retryable = True


class CandidateProcessingTestCase(unittest.TestCase):
    def test_full_page_mode_returns_one_region(self):
        self.assertEqual(ocr_page_regions(2000, "full"), [(0, 2000)])

    def test_thirds_mode_remains_available_for_comparison(self):
        regions = ocr_page_regions(2000, "thirds")

        self.assertEqual(len(regions), 3)
        self.assertEqual(regions[0][0], 0)
        self.assertEqual(regions[-1][1], 2000)

    def test_normal_ocr_text_is_not_replaced_by_native_text(self):
        extraction = S2ExtractionResult(
            parse_source="qwen_fallback",
            raw_text="OCR extracted resume text " * 20,
        )

        result = prefer_native_pdf_text(
            extraction,
            "Native PDF resume text " * 20,
        )

        self.assertIs(result, extraction)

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
            {"recalled_count": 2, "succeeded_count": 1, "failed_count": 1,
             "scored_count":1, "processed_count":2},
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
