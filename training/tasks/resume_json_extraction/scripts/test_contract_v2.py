import unittest

from prepare_dataset import PreparationError, project_resume
from validate_dataset import ValidationFailure, validate_target


V1_FIELDS = ("basics", "work", "education", "skills")
V2_FIELDS = ("basics", "work", "education", "projects", "skills")
SCHEMA_V2 = {
    "required": list(V2_FIELDS),
    "properties": {
        "basics": {
            "required": ["name", "label", "email", "phone"],
        },
        "work": {
            "type": "array",
            "items": {
                "required": ["name", "position", "startDate", "endDate", "summary"],
                "properties": {key: {"type": "string"} for key in ["name", "position", "startDate", "endDate", "summary"]},
            },
        },
        "education": {
            "type": "array",
            "items": {
                "required": ["institution", "area", "studyType", "startDate", "endDate"],
                "properties": {key: {"type": "string"} for key in ["institution", "area", "studyType", "startDate", "endDate"]},
            },
        },
        "projects": {
            "type": "array",
            "items": {
                "required": ["name", "description", "startDate", "endDate", "keywords"],
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "startDate": {"type": "string"},
                    "endDate": {"type": "string"},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "skills": {
            "type": "array",
            "items": {
                "required": ["name", "keywords"],
                "properties": {
                    "name": {"type": "string"},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}


SOURCE = {
    "basics": {"name": "Ada", "label": "Engineer", "email": "a@example.com", "phone": "123"},
    "work": [],
    "education": [],
    "projects": [
        {
            "name": "Compiler",
            "roles": ["Lead"],
            "description": "Built a compiler.",
            "keywords": ["Python", "LLVM"],
        }
    ],
    "skills": [{"name": "Programming", "keywords": ["Python"]}],
}


class ContractV2Tests(unittest.TestCase):
    def test_v1_projection_remains_unchanged(self):
        projected = project_resume(SOURCE, V1_FIELDS)
        self.assertEqual(tuple(projected), V1_FIELDS)
        self.assertNotIn("projects", projected)

    def test_v2_maps_legacy_project_shape(self):
        projected = project_resume(SOURCE, V2_FIELDS)
        self.assertEqual(tuple(projected), V2_FIELDS)
        self.assertEqual(projected["projects"][0]["description"], "Built a compiler.")
        self.assertEqual(projected["projects"][0]["keywords"], ["Python", "LLVM"])
        validate_target(projected, SCHEMA_V2, "target")

    def test_unknown_contract_field_is_rejected(self):
        with self.assertRaises(PreparationError):
            project_resume(SOURCE, (*V2_FIELDS, "awards"))

    def test_project_keywords_must_be_string_array(self):
        projected = project_resume(SOURCE, V2_FIELDS)
        projected["projects"][0]["keywords"] = "Python"
        with self.assertRaises(ValidationFailure):
            validate_target(projected, SCHEMA_V2, "target")


if __name__ == "__main__":
    unittest.main()
