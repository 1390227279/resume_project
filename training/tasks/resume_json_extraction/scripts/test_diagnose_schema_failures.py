import unittest

from diagnose_schema_failures import classify_schema_failure


class SchemaFailureDiagnosisTests(unittest.TestCase):
    def test_flattened_basics_and_missing_top_level(self):
        value = {
            "name": "Ada",
            "email": "ada@example.com",
            "work": [],
            "education": [],
            "skills": [],
        }
        categories, _ = classify_schema_failure(value, False)
        self.assertIn("BASICS_FLATTENED_TO_TOP_LEVEL", categories)
        self.assertIn("TOP_LEVEL_MISSING_FIELDS", categories)
        self.assertIn("TOP_LEVEL_EXTRA_FIELDS", categories)

    def test_nested_missing_extra_and_type_errors(self):
        value = {
            "basics": {"name": "Ada", "label": "Engineer", "email": "a@b", "phone": 1},
            "work": [{"name": "A", "position": "B", "startDate": "", "endDate": ""}],
            "education": [],
            "skills": [{"name": "Python", "keywords": "FastAPI", "level": "expert"}],
        }
        categories, _ = classify_schema_failure(value, True)
        self.assertIn("GENERATION_TRUNCATED", categories)
        self.assertIn("BASICS_FIELD_TYPE", categories)
        self.assertIn("WORK_ITEM_MISSING_FIELDS", categories)
        self.assertIn("SKILLS_ITEM_EXTRA_FIELDS", categories)
        self.assertIn("SKILLS_KEYWORDS_NOT_ARRAY", categories)

    def test_root_syntax_error_is_distinct_from_missing_json(self):
        categories, issues = classify_schema_failure(
            None,
            True,
            {"message": "Unterminated string", "position": 42},
        )
        self.assertIn("GENERATION_TRUNCATED", categories)
        self.assertIn("ROOT_JSON_SYNTAX_ERROR", categories)
        self.assertEqual(issues[-1]["position"], 42)


if __name__ == "__main__":
    unittest.main()
