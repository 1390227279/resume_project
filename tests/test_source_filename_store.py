import json
import os
import tempfile
import unittest

from src.api.source_filename_store import (
    load_source_filename_map,
    save_source_filename_map,
)


class SourceFilenameStoreTestCase(unittest.TestCase):
    def test_mapping_round_trip_only_keeps_indexed_safe_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "source_filenames.json")
            save_source_filename_map(
                path,
                {
                    "RESUME_A.pdf": "程序员.pdf",
                    "RESUME_B.pdf": "../unsafe.pdf",
                    "RESUME_NOT_INDEXED.pdf": "ignored.pdf",
                },
                ["RESUME_A.pdf", "RESUME_B.pdf"],
            )

            result = load_source_filename_map(
                path,
                ["RESUME_A.pdf", "RESUME_B.pdf"],
            )

            self.assertEqual(result, {"RESUME_A.pdf": "程序员.pdf"})
            if os.name != "nt":
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_loading_filters_unindexed_entries_from_existing_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "source_filenames.json")
            with open(path, "w", encoding="utf-8") as mapping_file:
                json.dump(
                    {
                        "version": 1,
                        "source_filenames": {
                            "RESUME_A.pdf": "a.pdf",
                            "RESUME_OLD.pdf": "old.pdf",
                        },
                    },
                    mapping_file,
                )

            result = load_source_filename_map(path, ["RESUME_A.pdf"])

            self.assertEqual(result, {"RESUME_A.pdf": "a.pdf"})

    def test_missing_mapping_file_loads_as_empty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "missing.json")

            self.assertEqual(load_source_filename_map(path, ["RESUME_A.pdf"]), {})


if __name__ == "__main__":
    unittest.main()
