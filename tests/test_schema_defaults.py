import unittest

from pydantic import ValidationError

from src.api.schemas import (
    AIEvaluationSchema,
    EducationModel,
    ParsedResumeSchema,
    SkillModel,
    WorkModel,
)


class SchemaDefaultsTestCase(unittest.TestCase):
    def test_parsed_resume_defaults_do_not_invent_candidate_data(self):
        parsed_resume = ParsedResumeSchema()

        self.assertEqual(
            parsed_resume.basics.model_dump(),
            {"name": "", "label": "", "email": "", "phone": ""},
        )
        self.assertEqual(parsed_resume.work, [])
        self.assertEqual(parsed_resume.education, [])
        self.assertEqual(parsed_resume.skills, [])

        self.assertEqual(WorkModel().name, "")
        self.assertEqual(WorkModel().position, "")
        self.assertEqual(EducationModel().institution, "")
        self.assertEqual(EducationModel().area, "")
        self.assertEqual(SkillModel().name, "")

    def test_ai_evaluation_defaults_are_empty_and_zero(self):
        evaluation = AIEvaluationSchema()

        self.assertEqual(evaluation.overall_score, 0)
        self.assertTrue(
            all(score == 0 for score in evaluation.radar_dimensions.model_dump().values())
        )
        self.assertEqual(evaluation.pros, [])
        self.assertEqual(evaluation.cons, [])
        self.assertEqual(evaluation.advice, "")

    def test_overall_score_must_be_between_zero_and_one_hundred(self):
        for score in (-1, 101):
            with self.subTest(score=score):
                with self.assertRaises(ValidationError):
                    AIEvaluationSchema(overall_score=score)


if __name__ == "__main__":
    unittest.main()
