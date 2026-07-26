import tempfile
import unittest
import hashlib
from unittest.mock import patch
from pathlib import Path

from src.api.upload_security import (
    UploadValidationError,
    configured_non_negative_int,
    save_pdf_upload,
)


class FakeUpload:
    def __init__(
        self,
        content: bytes,
        filename: str = "candidate.pdf",
        content_type: str = "application/pdf",
    ):
        self.filename = filename
        self.content_type = content_type
        self._content = content
        self._offset = 0

    async def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self._content) - self._offset
        chunk = self._content[self._offset:self._offset + size]
        self._offset += len(chunk)
        return chunk


class UploadSecurityTestCase(unittest.IsolatedAsyncioTestCase):
    def test_configured_limit_uses_confirmed_default_and_env_override(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(configured_non_negative_int("LIMIT", default=10), 10)
        with patch.dict("os.environ", {"LIMIT": "20"}, clear=True):
            self.assertEqual(configured_non_negative_int("LIMIT", default=10), 20)

    async def test_valid_pdf_uses_internal_filename(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            upload = FakeUpload(b"%PDF-1.7\nsynthetic test")
            saved = await save_pdf_upload(upload, temp_dir)

            self.assertEqual(saved.source_filename, "candidate.pdf")
            self.assertRegex(saved.internal_filename, r"^RESUME_[0-9A-F]{32}\.pdf$")
            self.assertNotIn("candidate", saved.path)
            self.assertEqual(Path(saved.path).read_bytes(), b"%PDF-1.7\nsynthetic test")
            self.assertEqual(
                saved.sha256,
                hashlib.sha256(b"%PDF-1.7\nsynthetic test").hexdigest(),
            )

    async def test_path_traversal_filename_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            upload = FakeUpload(b"%PDF-1.7", filename="../candidate.pdf")

            with self.assertRaises(UploadValidationError) as raised:
                await save_pdf_upload(upload, temp_dir)

            self.assertEqual(raised.exception.reason, "UNSAFE_FILENAME")
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

    async def test_control_character_filename_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            upload = FakeUpload(b"%PDF-1.7", filename="candidate\n.pdf")

            with self.assertRaises(UploadValidationError) as raised:
                await save_pdf_upload(upload, temp_dir)

            self.assertEqual(raised.exception.reason, "UNSAFE_FILENAME")

    async def test_non_pdf_mime_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            upload = FakeUpload(b"%PDF-1.7", content_type="application/octet-stream")

            with self.assertRaises(UploadValidationError) as raised:
                await save_pdf_upload(upload, temp_dir)

            self.assertEqual(raised.exception.reason, "UNSUPPORTED_FILE_TYPE")

    async def test_invalid_pdf_signature_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            upload = FakeUpload(b"not a pdf")

            with self.assertRaises(UploadValidationError) as raised:
                await save_pdf_upload(upload, temp_dir)

            self.assertEqual(raised.exception.reason, "INVALID_PDF_FILE")
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

    async def test_oversized_partial_file_is_removed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            upload = FakeUpload(b"%PDF-123456789")

            with self.assertRaises(UploadValidationError) as raised:
                await save_pdf_upload(upload, temp_dir, max_size_bytes=8)

            self.assertEqual(raised.exception.reason, "FILE_TOO_LARGE")
            self.assertEqual(list(Path(temp_dir).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
