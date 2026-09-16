#!/usr/bin/env python3

import json
import tempfile
import unittest
from pathlib import Path

from view_saved_json import RunSpec, build_comparison, canonical_sample_id


class ViewSavedJsonTests(unittest.TestCase):
    def test_short_number_becomes_sample_id(self):
        self.assertEqual(canonical_sample_id("41"), "OCRJSON_deepseek_resume_0041")
        self.assertEqual(canonical_sample_id("0041"), "OCRJSON_deepseek_resume_0041")

    def test_build_comparison_formats_gold_and_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = root / "validation.jsonl"
            run = root / "run"
            run.mkdir()
            target = {"basics": {}, "work": [], "education": [], "skills": []}
            prepared.write_text(
                json.dumps(
                    {
                        "sample_id": "OCRJSON_deepseek_resume_0041",
                        "split": "validation",
                        "image": "data/images/example.png",
                        "target": target,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            prediction = {
                "sample_id": "OCRJSON_deepseek_resume_0041",
                "raw_output": json.dumps(target),
                "generation_stop_reason": "eos",
                "output_tokens": 10,
            }
            (run / "predictions.jsonl").write_text(
                json.dumps(prediction) + "\n", encoding="utf-8"
            )

            report = build_comparison(
                "0041", [RunSpec("测试运行", run)], prepared
            )
            self.assertIn("样本 JSON 对比：OCRJSON_deepseek_resume_0041", report)
            self.assertIn("标准答案（Gold JSON）", report)
            self.assertIn("## 测试运行", report)
            self.assertIn('"work": []', report)


if __name__ == "__main__":
    unittest.main()
