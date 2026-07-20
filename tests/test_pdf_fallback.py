import unittest

from src.api.candidate_processing import pdf_strip_fallback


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


if __name__ == "__main__":
    unittest.main()
