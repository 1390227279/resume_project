import json
import unittest

from src.api.model_contract import (
    DIRECT_JSON_SOURCE,
    QWEN_FALLBACK_SOURCE,
    combine_s2_results,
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


if __name__ == "__main__":
    unittest.main()
