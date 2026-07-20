import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from src.stage2_vision.adapter_contract import (
    AdapterManifest,
    load_adapter_manifest,
    verify_adapter_artifacts,
)
from src.stage2_vision.runtime_config import configured_ocr_model


def manifest_payload(artifact_bytes: bytes) -> dict:
    return {
        "schema_version": "1.0",
        "adapter_id": "synthetic-ocr-lora-v1",
        "base_model": "deepseek-ocr",
        "runtime_model": "deepseek-ocr-adapter:v1",
        "framework": "merged_ollama",
        "training_data_scope": "synthetic",
        "training_steps": 1,
        "trainable_parameters": 1024,
        "initial_loss": 2.5,
        "final_loss": 2.0,
        "created_at": "2026-07-20T00:00:00Z",
        "artifacts": [
            {
                "path": "adapter.bin",
                "sha256": hashlib.sha256(artifact_bytes).hexdigest(),
                "size_bytes": len(artifact_bytes),
            }
        ],
    }


class AdapterContractTestCase(unittest.TestCase):
    def test_manifest_and_artifact_hash_are_validated(self):
        artifact_bytes = b"synthetic adapter artifact"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "adapter.bin").write_bytes(artifact_bytes)
            manifest_path = root / "adapter_manifest.json"
            manifest_path.write_text(
                json.dumps(manifest_payload(artifact_bytes)),
                encoding="utf-8",
            )

            manifest = load_adapter_manifest(manifest_path)
            verify_adapter_artifacts(manifest, root)

            self.assertEqual(manifest.training_steps, 1)
            self.assertEqual(manifest.runtime_model, "deepseek-ocr-adapter:v1")

    def test_manifest_rejects_missing_backprop_record(self):
        payload = manifest_payload(b"artifact")
        payload["training_steps"] = 0

        with self.assertRaises(ValidationError):
            AdapterManifest.model_validate(payload)

    def test_manifest_rejects_path_traversal(self):
        payload = manifest_payload(b"artifact")
        payload["artifacts"][0]["path"] = "../adapter.bin"

        with self.assertRaises(ValidationError):
            AdapterManifest.model_validate(payload)

    def test_runtime_model_can_be_selected_directly(self):
        with patch.dict(
            os.environ,
            {"RESUME_OCR_MODEL": "deepseek-ocr-adapter:v1"},
            clear=True,
        ):
            self.assertEqual(
                configured_ocr_model(),
                "deepseek-ocr-adapter:v1",
            )

    def test_runtime_model_can_be_selected_by_manifest(self):
        artifact_bytes = b"synthetic adapter artifact"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest_path = root / "adapter_manifest.json"
            manifest_path.write_text(
                json.dumps(manifest_payload(artifact_bytes)),
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"RESUME_OCR_ADAPTER_MANIFEST": str(manifest_path)},
                clear=True,
            ):
                self.assertEqual(
                    configured_ocr_model(),
                    "deepseek-ocr-adapter:v1",
                )


if __name__ == "__main__":
    unittest.main()
