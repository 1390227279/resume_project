from __future__ import annotations

import unittest

from build_unified_evaluation_report import build_unified_report


def section(fields: dict) -> dict:
    return {
        "precision": 0.9,
        "recall": 0.8,
        "f1": 0.8470588235,
        "matched_items": 8,
        "predicted_items": 9,
        "gold_items": 10,
        "fields": fields,
    }


class UnifiedReportTests(unittest.TestCase):
    def test_combines_strict_and_semantic_metrics_without_a_composite(self) -> None:
        strict = {
            "sample_count": 10,
            "json_parse_rate": 0.9,
            "schema_valid_rate": 0.8,
            "basics_field_accuracy": 0.95,
            "work": section({
                "name": {"accuracy": 0.9},
                "position": {"accuracy": 0.8},
                "startDate": {"accuracy": 0.9},
                "endDate": {"accuracy": 0.9},
                "summary": {"lexical_mean": 0.7},
            }),
            "education": section({
                "institution": {"accuracy": 0.9},
                "area": {"accuracy": 0.8},
                "studyType": {"accuracy": 0.8},
                "startDate": {"accuracy": 0.9},
                "endDate": {"accuracy": 0.9},
            }),
            "projects": section({
                "name": {"accuracy": 0.9},
                "description": {"lexical_mean": 0.7},
                "startDate": {"accuracy": 0.9},
                "endDate": {"accuracy": 0.9},
                "keywords": {"f1": 0.8},
            }),
            "skills": section({
                "name": {"accuracy": 0.9},
                "keywords": {"f1": 0.8},
            }),
            "complete_success_rate": 0.5,
            "hallucination_rate": 0.1,
            "empty_output_rate": 0.0,
            "truncation_rate": 0.0,
            "repetitive_output_rate": 0.0,
            "failure_counts": {"SCHEMA_INVALID": 2},
            "latency_seconds_mean": 1.0,
            "latency_seconds_max": 2.0,
            "peak_gpu_memory_mb": 100.0,
        }
        semantic = {
            "sample_count": 10,
            "json_parse_rate": 0.9,
            "schema_valid_rate": 0.8,
            "semantic_coverage_rate": 0.8,
            "structured_samples_evaluated": 8,
            "skipped_samples": [{}, {}],
            "semantic_metric": {"metric": "bertscore_f1", "available": True},
            "semantic_means": {
                "work.position": 0.9,
                "work.summary": 0.85,
                "education.area": 0.9,
                "education.studyType": 0.9,
                "projects.description": 0.84,
            },
            "semantic_sample_counts": {
                "work.position": 7,
                "work.summary": 7,
                "education.area": 6,
                "education.studyType": 6,
                "projects.description": 5,
            },
        }
        report = build_unified_report(strict, semantic, candidate_id="candidate", split="validation")
        self.assertFalse(report["metric_policy"]["single_composite_score"])
        self.assertEqual(report["sections"]["work"]["fields"]["summary"]["bertscore_f1"], 0.85)
        self.assertAlmostEqual(
            report["sections"]["work"]["item_detection"]["schema_coverage_adjusted_f1"],
            0.8470588235 * 0.8,
        )

    def test_rejects_mismatched_coverage(self) -> None:
        with self.assertRaises(RuntimeError):
            build_unified_report(
                {"sample_count": 1, "json_parse_rate": 1.0, "schema_valid_rate": 1.0},
                {
                    "sample_count": 1,
                    "json_parse_rate": 0.0,
                    "schema_valid_rate": 1.0,
                    "semantic_metric": {"available": True},
                },
                candidate_id="candidate",
                split="validation",
            )


if __name__ == "__main__":
    unittest.main()
