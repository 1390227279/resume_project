import unittest

from metrics_v2 import (
    date_equal,
    evaluate_resume_v2,
    normalize_resume_shape_v2,
    parse_prediction_v2,
    repair_incomplete_json_object,
    schema_valid_v2,
    summarize_records_v2,
)


GOLD = {
    "basics": {
        "name": "Emily Carter",
        "label": "Project Assistant",
        "email": "emily.carter@example.com",
        "phone": "+1 (202) 555-0142",
    },
    "work": [
        {
            "name": "Greenfield Agritech Solutions",
            "position": "Project Assistant",
            "startDate": "2014-12",
            "endDate": "2015-12",
            "summary": "Supported a rural agriculture programme.",
        }
    ],
    "education": [
        {
            "institution": "Midlands State University",
            "area": "Development Studies",
            "studyType": "Bachelor of Arts",
            "startDate": "",
            "endDate": "2014",
        }
    ],
    "projects": [
        {
            "name": "Field Survey",
            "description": "Coordinated a field survey.",
            "startDate": "2014-01",
            "endDate": "2014-03",
            "keywords": ["Excel", "GIS"],
        }
    ],
    "skills": [{"name": "Data", "keywords": ["Excel", "GIS"]}],
}


class MetricsV2Tests(unittest.TestCase):
    def test_schema_and_parse(self):
        self.assertTrue(schema_valid_v2(GOLD))
        parsed = parse_prediction_v2(__import__("json").dumps(GOLD))
        self.assertTrue(parsed.json_parse_ok)
        self.assertTrue(parsed.schema_valid)

    def test_regex_normalization(self):
        predicted = {**GOLD, "basics": {**GOLD["basics"], "phone": "202-555-0142"}}
        result = evaluate_resume_v2(predicted, GOLD)
        self.assertTrue(result["basics"]["field_match"]["phone"])
        self.assertTrue(date_equal("December 2015", "2015-12"))
        self.assertFalse(date_equal("2015-12-03", "2015-12"))

    def test_swapped_company_and_position_align_but_are_diagnosed(self):
        predicted = {
            **GOLD,
            "work": [
                {
                    **GOLD["work"][0],
                    "name": GOLD["work"][0]["position"],
                    "position": GOLD["work"][0]["name"],
                }
            ],
        }
        result = evaluate_resume_v2(predicted, GOLD)
        self.assertEqual(result["work"]["f1"], 1.0)
        self.assertEqual(result["work"]["cross_field_swaps"], 1)
        self.assertEqual(result["work"]["fields"]["name"]["accuracy"], 0.0)
        self.assertEqual(result["work"]["fields"]["position"]["accuracy"], 0.0)

    def test_projects_and_semantic_hook(self):
        predicted = {
            **GOLD,
            "projects": [
                {
                    **GOLD["projects"][0],
                    "description": "Managed an on-site survey.",
                    "keywords": ["GIS", "Python"],
                }
            ],
        }
        result = evaluate_resume_v2(predicted, GOLD, semantic_scorer=lambda _p, _g: 0.91)
        self.assertEqual(result["projects"]["f1"], 1.0)
        self.assertAlmostEqual(result["projects"]["fields"]["description"]["semantic_mean"], 0.91)
        self.assertAlmostEqual(result["projects"]["fields"]["keywords"]["precision"], 0.5)
        self.assertAlmostEqual(result["projects"]["fields"]["keywords"]["recall"], 0.5)

    def test_unmatched_prediction_counts_as_hallucination(self):
        predicted = {
            **GOLD,
            "skills": GOLD["skills"] + [{"name": "Invented", "keywords": ["False"]}],
        }
        result = evaluate_resume_v2(predicted, GOLD)
        self.assertGreater(result["hallucination_rate"], 0.0)
        self.assertEqual(result["skills"]["unmatched_predicted"], 1)

    def test_safe_normalization_only_repairs_shape(self):
        malformed = {
            "basics": {"name": "Emily Carter", "unexpected": "drop me"},
            "work": [{"name": "Visible Company", "position": "Engineer"}],
            "education": [],
            "projects": [{"name": "Visible Project", "keywords": "Python"}],
            "skills": [],
            "statistics": {"score": 99},
        }
        normalized, actions = normalize_resume_shape_v2(malformed)
        self.assertTrue(schema_valid_v2(normalized))
        self.assertEqual(normalized["work"][0]["name"], "Visible Company")
        self.assertEqual(normalized["projects"][0]["keywords"], ["Python"])
        self.assertNotIn("statistics", normalized)
        self.assertGreater(actions["fill_missing_scalar"], 0)
        self.assertGreater(actions["drop_extra_field"], 0)

    def test_summary_reports_conditional_and_coverage_adjusted_metrics(self):
        counts = evaluate_resume_v2(GOLD, GOLD)
        summary = summarize_records_v2(
            [
                {"schema_valid": True, "json_parse_ok": True, "counts": counts},
                {
                    "schema_valid": False,
                    "json_parse_ok": False,
                    "counts": None,
                    "error": "JSON_NOT_FOUND",
                },
            ]
        )
        self.assertEqual(summary["conditional_metrics"]["schema_coverage"], 0.5)
        self.assertEqual(summary["conditional_metrics"]["work"]["f1"], 1.0)
        self.assertEqual(summary["coverage_adjusted_metrics"]["work"]["f1"], 0.5)

    def test_suffix_repair_closes_only_open_string_and_containers(self):
        value, suffix = repair_incomplete_json_object(
            '{"basics":{"name":"Emily',
        )
        self.assertEqual(value, {"basics": {"name": "Emily"}})
        self.assertEqual(suffix, '"}}')

    def test_suffix_repair_rejects_middle_syntax_error(self):
        value, suffix = repair_incomplete_json_object('{"a":1}{"b":')
        self.assertIsNone(value)
        self.assertEqual(suffix, "")


if __name__ == "__main__":
    unittest.main()
