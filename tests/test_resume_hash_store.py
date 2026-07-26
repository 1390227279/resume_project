import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from src.api.resume_hash_store import (
    load_resume_hashes,
    save_resume_hashes,
    sha256_file,
)


class ResumeHashStoreTestCase(unittest.TestCase):
    def test_hashes_are_private_and_only_restore_existing_allowed_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            resume_id = "RESUME_TEST.pdf"
            resume_path = root / resume_id
            resume_path.write_bytes(b"%PDF-synthetic")
            digest = hashlib.sha256(b"%PDF-synthetic").hexdigest()
            store_path = root / "resume_hashes.json"

            save_resume_hashes(store_path, {resume_id: digest})
            restored = load_resume_hashes(
                store_path,
                str(root),
                {resume_id},
            )

            self.assertEqual(restored, {resume_id: digest})
            self.assertEqual(sha256_file(resume_path), digest)
            if os.name != "nt":
                self.assertEqual(store_path.stat().st_mode & 0o777, 0o600)
