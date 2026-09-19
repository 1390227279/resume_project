import json
import unittest

from src.api.model_contract import (
    DIRECT_JSON_SOURCE,
    MAX_FALLBACK_TEXT_CHARS,
    QWEN_FALLBACK_SOURCE,
    TRUNCATION_MARKER,
    combine_s2_results,
    normalize_qwen_fallback_output,
    normalize_s2_output,
    validate_ai_evaluation_output,
)
from src.api.schemas import AIEvaluationSchema, CandidateData


def parsed_resume(name: str = "") -> dict:
    return {
        "basics": {
            "name": name,
            "label": "",
            "email": "",
            "phone": "",
        },
        "education": [],
        "work": [],
        "skills": [],
    }


class ModelContractTestCase(unittest.TestCase):
    def test_markdown_wrapped_direct_json_is_validated(self):
        payload = f"```json\n{json.dumps(parsed_resume('候选人{A}'), ensure_ascii=False)}\n```"

        result = normalize_s2_output(payload)

        self.assertEqual(result.parse_source, DIRECT_JSON_SOURCE)
        self.assertEqual(result.parsed_resume["basics"]["name"], "候选人{A}")
        self.assertEqual(result.raw_text, "")

    def test_incomplete_json_uses_qwen_fallback(self):
        raw_output = '{"basics": {"name": "候选人"}}'

        result = normalize_s2_output(raw_output)

        self.assertEqual(result.parse_source, QWEN_FALLBACK_SOURCE)
        self.assertIsNone(result.parsed_resume)
        self.assertEqual(result.raw_text, raw_output)

    def test_tail_repair_accepts_complete_resume_prefix(self):
        raw_output = (
            '{"basics":{"name":"候选人"},"education":[],"work":[],"skills":['
        )

        result = normalize_s2_output(raw_output)

        self.assertEqual(result.parse_source, DIRECT_JSON_SOURCE)
        self.assertEqual(result.parsed_resume["basics"]["name"], "候选人")

    def test_unified_s2_payload_accepts_parsed_resume(self):
        result = normalize_s2_output(
            {
                "parse_source": DIRECT_JSON_SOURCE,
                "raw_text": "",
                "parsed_resume": parsed_resume("候选人"),
            }
        )

        self.assertEqual(result.parse_source, DIRECT_JSON_SOURCE)
        self.assertEqual(result.parsed_resume["basics"]["name"], "候选人")

    def test_direct_fragments_are_merged_and_deduplicated(self):
        first = parsed_resume("候选人")
        first["skills"] = [{"name": "Python", "keywords": ["FastAPI"]}]
        second = parsed_resume()
        second["education"] = [
            {
                "institution": "示例大学",
                "area": "计算机",
                "studyType": "本科",
                "startDate": "",
                "endDate": "",
            }
        ]
        second["skills"] = first["skills"]

        result = combine_s2_results(
            [normalize_s2_output(first), normalize_s2_output(second)]
        )

        self.assertEqual(result.parse_source, DIRECT_JSON_SOURCE)
        self.assertEqual(result.parsed_resume["basics"]["name"], "候选人")
        self.assertEqual(len(result.parsed_resume["education"]), 1)
        self.assertEqual(len(result.parsed_resume["skills"]), 1)

    def test_mixed_fragments_keep_content_for_qwen_fallback(self):
        result = combine_s2_results(
            [
                normalize_s2_output(parsed_resume("候选人")),
                normalize_s2_output("第二页 OCR 文本"),
            ]
        )

        self.assertEqual(result.parse_source, QWEN_FALLBACK_SOURCE)
        self.assertIsNone(result.parsed_resume)
        self.assertIn("候选人", result.raw_text)
        self.assertIn("第二页 OCR 文本", result.raw_text)

    def test_fallback_text_has_a_hard_length_limit_and_keeps_both_ends(self):
        long_text = "HEAD" + ("x" * (MAX_FALLBACK_TEXT_CHARS + 1000)) + "TAIL"

        result = combine_s2_results([normalize_s2_output(long_text)])

        self.assertEqual(len(result.raw_text), MAX_FALLBACK_TEXT_CHARS)
        self.assertTrue(result.raw_text.startswith("HEAD"))
        self.assertTrue(result.raw_text.endswith("TAIL"))
        self.assertIn(TRUNCATION_MARKER.strip(), result.raw_text)

    def test_candidate_exposes_source_and_parse_path(self):
        candidate = CandidateData(
            resume_id="RESUME_TEST",
            source_filename="candidate.pdf",
            parse_source=DIRECT_JSON_SOURCE,
            parsed_resume=parsed_resume(),
            ai_evaluation=AIEvaluationSchema(),
        )

        self.assertEqual(candidate.source_filename, "candidate.pdf")
        self.assertEqual(candidate.parse_source, DIRECT_JSON_SOURCE)

    def test_model_evaluation_requires_all_radar_dimensions(self):
        incomplete_evaluation = {
            "overall_score": 80,
            "radar_dimensions": {"technical": 80},
            "pros": [],
            "cons": [],
            "advice": "",
        }

        with self.assertRaises(ValueError):
            validate_ai_evaluation_output(incomplete_evaluation)

    def test_complete_model_evaluation_is_validated(self):
        evaluation = {
            "overall_score": 80,
            "radar_dimensions": {
                "technical": 80,
                "experience": 80,
                "education": 80,
                "communication": 80,
                "leadership": 80,
                "stability": 80,
            },
            "pros": [],
            "cons": [],
            "advice": "",
        }

        result = validate_ai_evaluation_output(evaluation)

        self.assertEqual(result["overall_score"], 80)
        self.assertEqual(len(result["radar_dimensions"]), 6)

    def test_qwen_fallback_accepts_legacy_partial_json(self):
        result = normalize_qwen_fallback_output(
            {
                "parsed_resume": {
                    "basics": {"name": "Synthetic Candidate"},
                    "work": [
                        {
                            "company": "Example Company",
                            "position": "Engineer",
                        }
                    ],
                    "skills": [{"name": "Python", "keywords": ["FastAPI"]}],
                },
                "ai_evaluation": {
                    "overall_score": 80,
                    "radar_dimensions": {"technical": 85},
                    "pros": "Python experience",
                },
            }
        )

        self.assertEqual(
            result["parsed_resume"]["work"][0]["name"],
            "Example Company",
        )
        self.assertEqual(result["parsed_resume"]["education"], [])
        self.assertEqual(result["ai_evaluation"]["pros"], ["Python experience"])
        self.assertEqual(result["ai_evaluation"]["radar_dimensions"]["experience"], 0)
        self.assertEqual(result["ai_evaluation"]["cons"], [])

    def test_qwen_fallback_rejects_missing_top_level_payloads(self):
        with self.assertRaises(ValueError):
            normalize_qwen_fallback_output({"parsed_resume": {"basics": {}}})

    def test_qwen_fallback_normalizes_unstable_model_field_types(self):
        result = normalize_qwen_fallback_output(
            {
                "parsed_resume": {
                    "basics": {"name": ["Synthetic", "Candidate"], "phone": 123},
                    "education": {"school": "Example University", "degree": "BSc"},
                    "work": {"company": "Example Company", "summary": ["API", "ML"]},
                    "skills": ["Python", {"name": "Backend", "keywords": "FastAPI"}],
                },
                "ai_evaluation": {
                    "overall_score": "85/100",
                    "radar_dimensions": {
                        "technical": "90分",
                        "experience": 101,
                    },
                    "pros": {"first": "Strong Python"},
                    "cons": None,
                    "advice": ["Ask about APIs", "Ask about deployment"],
                },
            }
        )

        self.assertEqual(result["parsed_resume"]["basics"]["phone"], "123")
        self.assertEqual(result["parsed_resume"]["education"][0]["institution"], "Example University")
        self.assertEqual(result["parsed_resume"]["skills"][0]["name"], "Python")
        self.assertEqual(result["parsed_resume"]["skills"][1]["keywords"], ["FastAPI"])
        self.assertEqual(result["ai_evaluation"]["overall_score"], 85)
        self.assertEqual(result["ai_evaluation"]["radar_dimensions"]["technical"], 90)
        self.assertEqual(result["ai_evaluation"]["radar_dimensions"]["experience"], 100)
        self.assertEqual(result["ai_evaluation"]["cons"], [])


if __name__ == "__main__":
    unittest.main()
