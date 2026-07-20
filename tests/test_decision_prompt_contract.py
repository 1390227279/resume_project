import unittest

from src.stage3_decision.decision_agent import (
    EvaluateRequest,
    FALLBACK_SYSTEM_PROMPT,
    STRUCTURED_SYSTEM_PROMPT,
    build_evaluation_prompts,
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


if __name__ == "__main__":
    unittest.main()
