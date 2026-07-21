import unittest

import torch

from src.stage3_decision.decision_agent import (
    EvaluateRequest,
    FALLBACK_SYSTEM_PROMPT,
    STRUCTURED_SYSTEM_PROMPT,
    build_repair_messages,
    build_evaluation_prompts,
    parse_model_response,
    prepare_model_inputs,
)


class FakeBatch(dict):
    def __getattr__(self, name):
        return self[name]

    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, texts, return_tensors):
        return FakeBatch(
            input_ids=torch.arange(20).reshape(1, 20),
            attention_mask=torch.ones((1, 20), dtype=torch.long),
        )


class DecisionPromptContractTestCase(unittest.TestCase):
    def test_fallback_prompt_uses_exact_resume_schema_fields(self):
        request = EvaluateRequest(
            jd_text="Python backend",
            resume_text="Synthetic candidate with FastAPI experience",
        )

        system_prompt, user_prompt = build_evaluation_prompts(request)

        self.assertEqual(system_prompt, FALLBACK_SYSTEM_PROMPT)
        self.assertIn('"work": [{"name": ""', system_prompt)
        self.assertNotIn('"company"', system_prompt)
        self.assertIn('"label": ""', system_prompt)
        self.assertIn('"startDate": ""', system_prompt)
        self.assertIn("Synthetic candidate", user_prompt)

    def test_structured_prompt_only_requests_evaluation(self):
        request = EvaluateRequest(
            jd_text="Python backend",
            parsed_resume={
                "basics": {"name": "Synthetic Candidate"},
                "education": [],
                "work": [],
                "skills": [],
            },
        )

        system_prompt, user_prompt = build_evaluation_prompts(request)

        self.assertEqual(system_prompt, STRUCTURED_SYSTEM_PROMPT)
        self.assertIn('"ai_evaluation"', system_prompt)
        self.assertNotIn('"parsed_resume"', system_prompt)
        self.assertIn("Synthetic Candidate", user_prompt)

    def test_request_rejects_missing_resume_content(self):
        with self.assertRaises(ValueError):
            EvaluateRequest(jd_text="Python backend")

    def test_model_input_budget_keeps_prompt_beginning_and_ending(self):
        result = prepare_model_inputs(
            FakeTokenizer(),
            "synthetic prompt",
            "cpu",
            max_input_tokens=8,
        )

        self.assertEqual(result.input_ids.shape[-1], 8)
        self.assertEqual(result.input_ids.tolist(), [[0, 1, 2, 3, 4, 5, 18, 19]])
        self.assertEqual(result.attention_mask.shape[-1], 8)

    def test_partial_legacy_json_is_normalized(self):
        request = EvaluateRequest(
            jd_text="Python backend",
            resume_text="Synthetic candidate",
        )
        response = """```json
        {
          "parsed_resume": {
            "basics": {"name": "Synthetic Candidate"},
            "work": [{"company": "Example Company"}]
          },
          "ai_evaluation": {
            "overall_score": 80,
            "radar_dimensions": {"technical": 85}
          }
        }
        ```"""

        result = parse_model_response(response, request)

        self.assertEqual(
            result["parsed_resume"]["work"][0]["name"],
            "Example Company",
        )
        self.assertEqual(result["ai_evaluation"]["overall_score"], 80)

    def test_repair_messages_append_one_bounded_retry_instruction(self):
        messages = [{"role": "system", "content": "schema"}]

        repaired = build_repair_messages(messages, "{invalid json")

        self.assertEqual(repaired[-2]["role"], "assistant")
        self.assertEqual(repaired[-2]["content"], "{invalid json")
        self.assertIn("修复 JSON", repaired[-1]["content"])


if __name__ == "__main__":
    unittest.main()
