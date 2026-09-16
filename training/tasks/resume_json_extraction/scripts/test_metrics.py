import unittest

from metrics import (
    normalize_parsed_resume,
    parse_prediction,
    repetition_stats,
    sample_counts,
    schema_valid,
    summarize,
)


GOLD = {
    "basics": {"name": "Alice", "label": "Engineer", "email": "a@b.com", "phone": "1"},
    "work": [
        {
            "name": "Acme",
            "position": "Developer",
            "startDate": "2020",
            "endDate": "2024",
            "summary": "Built APIs",
        }
    ],
    "education": [],
    "skills": [{"name": "Python", "keywords": ["FastAPI"]}],
}


class MetricsTests(unittest.TestCase):
    def test_repetition_stats_flags_degenerate_output(self) -> None:
        repeated = "Use the prefix for comments. " * 100
        stats = repetition_stats(repeated)
        self.assertTrue(stats["repetitive"])
        self.assertGreaterEqual(stats["repeat_ratio"], 0.7)

    def test_repetition_stats_allows_short_normal_output(self) -> None:
        stats = repetition_stats('{"basics":{"name":"Ada"}}')
        self.assertFalse(stats["repetitive"])

    def test_valid_exact_prediction(self):
        parsed = parse_prediction("prefix\n" + __import__("json").dumps(GOLD) + "\nsuffix")
        self.assertTrue(parsed.json_parse_ok)
        self.assertTrue(parsed.schema_valid)
        counts = sample_counts(parsed.value, GOLD)
        self.assertTrue(counts["exact_match"])
        summary = summarize(
            [
                {
                    "json_parse_ok": True,
                    "schema_valid": True,
                    "raw_output": "{}",
                    "counts": counts,
                    "latency_seconds": 2.0,
                    "peak_gpu_memory_mb": 10,
                }
            ]
        )
        self.assertEqual(summary["complete_success_rate"], 1.0)
        self.assertEqual(summary["work"]["f1"], 1.0)
        self.assertEqual(summary["structured_samples_evaluated"], 1)

    def test_extra_schema_field_is_invalid(self):
        value = dict(GOLD)
        value["projects"] = []
        self.assertFalse(schema_valid(value))

    def test_safe_normalization_fills_missing_and_drops_extra_fields(self):
        value = {
            "basics": {"name": "Alice", "nickname": "Al"},
            "work": [{"name": "Acme", "summary": "Built APIs", "extra": "x"}],
            "education": [
                {"institution": "Example University", "studyType": None}
            ],
            "skills": [
                {"name": "Python", "keywords": ["FastAPI", 7], "extra": "x"}
            ],
            "projects": [],
        }
        normalized = normalize_parsed_resume(value)
        self.assertIsNotNone(normalized.value)
        self.assertTrue(schema_valid(normalized.value))
        self.assertEqual(normalized.value["basics"]["name"], "Alice")
        self.assertEqual(normalized.value["basics"]["email"], "")
        self.assertEqual(normalized.value["work"][0]["summary"], "Built APIs")
        self.assertEqual(normalized.value["work"][0]["position"], "")
        self.assertEqual(normalized.value["education"][0]["studyType"], "")
        self.assertEqual(normalized.value["skills"][0]["keywords"], ["FastAPI"])
        self.assertGreater(normalized.actions["fill_missing_scalar"], 0)
        self.assertGreater(normalized.actions["drop_extra_field"], 0)
        self.assertEqual(normalized.actions["replace_non_string_scalar"], 1)
        self.assertEqual(normalized.actions["drop_non_string_keyword"], 1)

    def test_safe_normalization_does_not_repair_invalid_json(self):
        parsed = parse_prediction('{"basics":')
        self.assertFalse(parsed.json_parse_ok)
        normalized = normalize_parsed_resume(parsed.value)
        self.assertIsNone(normalized.value)
        self.assertEqual(normalized.actions, {})

    def test_safe_normalization_leaves_valid_schema_unchanged(self):
        normalized = normalize_parsed_resume(GOLD)
        self.assertEqual(normalized.value, GOLD)
        self.assertEqual(normalized.actions, {})

    def test_invalid_and_empty_outputs(self):
        self.assertEqual(parse_prediction("").error, "EMPTY_OUTPUT")
        self.assertEqual(parse_prediction("not json").error, "JSON_NOT_FOUND")
        summary = summarize(
            [
                {
                    "json_parse_ok": False,
                    "schema_valid": False,
                    "raw_output": "not json",
                    "error": "JSON_NOT_FOUND",
                }
            ]
        )
        self.assertIsNone(summary["hallucination_rate"])
        self.assertEqual(summary["structured_samples_evaluated"], 0)

    def test_broken_root_does_not_fall_back_to_nested_object(self):
        broken = '{"basics":{"name":"Ada","label":"Engineer"}'
        parsed = parse_prediction(broken)
        self.assertFalse(parsed.json_parse_ok)
        self.assertEqual(parsed.error, "JSON_NOT_FOUND")

    def test_hallucinated_item_is_counted(self):
        predicted = {**GOLD, "skills": GOLD["skills"] + [{"name": "Rust", "keywords": []}]}
        counts = sample_counts(predicted, GOLD)
        self.assertEqual(counts["skills_fp"], 1)
        self.assertEqual(counts["hallucinated_items"], 1)

    def test_field_diagnostics_preserve_partial_education_credit(self):
        gold = {
            **GOLD,
            "education": [
                {
                    "institution": "Tulane University",
                    "area": "Computer Information Systems",
                    "studyType": "Bachelor of Science",
                    "startDate": "",
                    "endDate": "2008",
                }
            ],
        }
        predicted = {
            **gold,
            "education": [
                {
                    "institution": "Tulane University",
                    "area": "Computer Information Systems",
                    "studyType": "Bachelor of Science",
                    "startDate": "",
                    "endDate": "2008-01-01",
                }
            ],
        }
        counts = sample_counts(predicted, gold)
        self.assertEqual(counts["education_tp"], 0)
        self.assertEqual(counts["education_diagnostic_matched_items"], 1)
        self.assertEqual(counts["education_field_institution_correct"], 1)
        self.assertEqual(counts["education_field_endDate_correct"], 0)
        summary = summarize(
            [
                {
                    "json_parse_ok": True,
                    "schema_valid": True,
                    "raw_output": "{}",
                    "counts": counts,
                }
            ]
        )
        diagnostics = summary["field_diagnostics"]["education"]
        self.assertEqual(diagnostics["matched_item_rate"], 1.0)
        self.assertEqual(diagnostics["field_accuracy"]["institution"], 1.0)
        self.assertEqual(diagnostics["field_accuracy"]["endDate"], 0.0)

    def test_field_diagnostics_align_reordered_items(self):
        first = {
            "institution": "Alpha University",
            "area": "CS",
            "studyType": "BS",
            "startDate": "2018",
            "endDate": "2022",
        }
        second = {
            "institution": "Beta University",
            "area": "AI",
            "studyType": "MS",
            "startDate": "2022",
            "endDate": "2024",
        }
        gold = {**GOLD, "education": [first, second]}
        predicted = {**gold, "education": [second, first]}
        counts = sample_counts(predicted, gold)
        self.assertEqual(counts["education_diagnostic_matched_items"], 2)
        self.assertEqual(counts["education_field_institution_correct"], 2)


if __name__ == "__main__":
    unittest.main()
