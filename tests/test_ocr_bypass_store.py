import json
import os
import tempfile
import unittest

from src.api.ocr_bypass_store import (
    load_ocr_bypass_ids,
    save_ocr_bypass_ids,
)


class OCRBypassStoreTestCase(unittest.TestCase):
    def test_round_trip_keeps_existing_safe_pdf_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_dir = os.path.join(temp_dir, "raw")
            os.makedirs(raw_dir)
            resume_id = "RESUME_SCAN.pdf"
            with open(os.path.join(raw_dir, resume_id), "wb") as pdf_file:
                pdf_file.write(b"%PDF-1.4\n")
            store_path = os.path.join(temp_dir, "ocr_bypass.json")

            save_ocr_bypass_ids(store_path, [resume_id])

            self.assertEqual(
                load_ocr_bypass_ids(store_path, raw_dir),
                {resume_id},
            )

    def test_load_ignores_missing_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store_path = os.path.join(temp_dir, "ocr_bypass.json")
            with open(store_path, "w", encoding="utf-8") as store_file:
                json.dump(
                    {"version": 1, "resume_ids": ["RESUME_MISSING.pdf"]},
                    store_file,
                )

            self.assertEqual(
                load_ocr_bypass_ids(store_path, temp_dir),
                set(),
            )

    def test_save_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError):
                save_ocr_bypass_ids(
                    os.path.join(temp_dir, "ocr_bypass.json"),
                    ["../private.pdf"],
                )


if __name__ == "__main__":
    unittest.main()
