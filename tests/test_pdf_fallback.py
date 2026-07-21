import unittest

from src.api.candidate_processing import pdf_strip_fallback, prefer_native_pdf_text
from src.api.model_contract import S2ExtractionResult


class PDFFallbackTestCase(unittest.TestCase):
    def test_overlapping_text_blocks_are_recovered(self):
        page_dict = {
            "blocks": [
                {
                    "type": 0,
                    "bbox": (0, 10, 100, 50),
                    "lines": [
                        {
                            "spans": [
                                {"text": "Synthetic"},
                                {"text": "Candidate"},
                            ]
                        }
                    ],
                },
                {
                    "type": 0,
                    "bbox": (0, 80, 100, 100),
                    "lines": [{"spans": [{"text": "Outside"}]}],
                },
            ]
        }

        result = pdf_strip_fallback(page_dict, 20, 60)

        self.assertEqual(result.parse_source, "qwen_fallback")
        self.assertEqual(result.raw_text, "Synthetic Candidate")

    def test_blank_strip_returns_empty_fallback_without_error(self):
        result = pdf_strip_fallback({"blocks": []}, 0, 100)

        self.assertEqual(result.parse_source, "qwen_fallback")
        self.assertEqual(result.raw_text, "")

    def test_native_pdf_text_replaces_ocr_fallback_for_digital_pdf(self):
        extraction = S2ExtractionResult(
            parse_source="qwen_fallback",
            raw_text="x" * 24000,
        )
        native_text = "Reliable PDF text " * 20

        result = prefer_native_pdf_text(extraction, native_text)

        self.assertEqual(result.parse_source, "qwen_fallback")
        self.assertEqual(result.raw_text, native_text.strip())

    def test_valid_direct_json_is_not_replaced_by_pdf_text(self):
        parsed_resume = {
            "basics": {"name": "", "label": "", "email": "", "phone": ""},
            "education": [],
            "work": [],
            "skills": [],
        }
        extraction = S2ExtractionResult(
            parse_source="deepseek_direct_json",
            parsed_resume=parsed_resume,
        )

        result = prefer_native_pdf_text(extraction, "Reliable PDF text " * 20)

        self.assertIs(result, extraction)


if __name__ == "__main__":
    unittest.main()
