from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from build_replay_mix import prepared_row, select_rows
from build_validation_manifest import validation_dataset_root
from train_lora import load_optional_validation_inputs, required_nonempty_sections, validate_initial_adapter


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(range(max(1, len(text) // 20)))


def target(index: int) -> dict:
    return {
        "basics": {"name": f"Person {index}", "label": "Engineer", "email": "", "phone": ""},
        "work": [],
        "education": [],
        "projects": [],
        "skills": [],
    }


class ReplayMixTests(unittest.TestCase):
    def test_token_bin_selection_is_deterministic(self) -> None:
        rows = [
            {
                "sample_id": f"sample-{index}",
                "target": target(index),
                "_resolved_image": f"/tmp/{index}.png",
            }
            for index in range(12)
        ]
        source = {
            "name": "replay",
            "sample_count": 6,
            "selection": "target_token_bins",
            "length_bins": 3,
        }
        first = select_rows(rows, source, FakeTokenizer(), 42)
        second = select_rows(rows, source, FakeTokenizer(), 42)
        self.assertEqual(
            [row["sample_id"] for row in first],
            [row["sample_id"] for row in second],
        )
        self.assertEqual(len(first), 6)

    def test_prepared_row_forces_the_short_prompt(self) -> None:
        row = {
            "sample_id": "sample-1",
            "resume_id": "resume-1",
            "split": "train",
            "image": "old.png",
            "prompt": "old prompt",
            "target": target(1),
            "messages": [],
            "metadata": {"privacy_level": "public_synthetic"},
            "_resolved_image": "/datasets/sample-1.png",
        }
        result = prepared_row(row, "v2_replay", "short prompt")
        self.assertEqual(result["image"], "/datasets/sample-1.png")
        self.assertEqual(result["prompt"], "short prompt")
        self.assertEqual(result["messages"][0]["content"], "<image>\nshort prompt")
        self.assertEqual(result["metadata"]["training_mix_source"], "v2_replay")


class InitialAdapterTests(unittest.TestCase):
    def test_initial_adapter_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "base"
            adapter = root / "adapter"
            base.mkdir()
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
            (adapter / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 4,
                        "lora_alpha": 8,
                        "target_modules": ["q_proj", "v_proj"],
                        "base_model_name_or_path": str(base),
                    }
                ),
                encoding="utf-8",
            )
            config = {
                "paths": {"base_model": str(base), "init_adapter": str(adapter)},
                "lora": {"rank": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj"]},
            }
            details = validate_initial_adapter(config)
            self.assertEqual(details["path"], str(adapter.resolve()))
            self.assertIn("adapter_model.safetensors", details["sha256"])

    def test_explicit_empty_required_sections_are_preserved(self) -> None:
        config = {
            "output_contract": {"required_nonempty_sections": []},
            "selection": {},
        }
        self.assertEqual(required_nonempty_sections(config), ())

    def test_validation_can_use_a_separate_dataset_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_root = root / "mixed"
            validation_root = root / "v3"
            image_path = validation_root / "data" / "images" / "sample.png"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(b"png")
            train_root.mkdir()

            data_path = root / "validation.jsonl"
            row = {
                "sample_id": "sample-1",
                "split": "validation",
                "image": "data/images/sample.png",
                "target": target(1),
                "prompt": "short prompt",
            }
            data_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            config_path = root / "config.yaml"
            config_path.write_text("config", encoding="utf-8")
            manifest_path = root / "validation-manifest.json"

            import hashlib

            sha256 = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            manifest_path.write_text(
                json.dumps(
                    {
                        "config_sha256": sha256(config_path),
                        "source_data_sha256": sha256(data_path),
                        "split": "validation",
                        "sample_ids": ["sample-1"],
                    }
                ),
                encoding="utf-8",
            )
            config = {
                "paths": {
                    "dataset_root": str(train_root),
                    "validation_dataset_root": str(validation_root),
                    "validation_data": str(data_path),
                    "validation_sample_ids": str(manifest_path),
                },
                "validation": {"enabled": True, "sample_count": 1, "split": "validation"},
                "prompt_source": "config",
                "prompt": "short prompt",
            }
            rows, details = load_optional_validation_inputs(config, config_path)
            self.assertEqual([item["sample_id"] for item in rows], ["sample-1"])
            self.assertEqual(details["dataset_root"], str(validation_root.resolve()))

    def test_validation_manifest_uses_validation_dataset_root(self) -> None:
        paths = {
            "dataset_root": "/prepared/train",
            "validation_dataset_root": "/datasets/v3",
        }
        self.assertEqual(validation_dataset_root(paths), Path("/datasets/v3").resolve())


if __name__ == "__main__":
    unittest.main()
