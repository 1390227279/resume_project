import os
import tempfile
import unittest
from pathlib import Path

from src.api.session_store import (
    load_session_state,
    save_session_state,
    valid_session_id,
)


class SessionStoreTestCase(unittest.TestCase):
    def test_session_state_round_trip_and_private_permissions(self):
        session_id = f"SESSION_{'A' * 32}"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "session_state.json"
            sessions = {
                session_id: {
                    "created_at": 1.0,
                    "last_seen": 2.0,
                    "cleanup_after": None,
                }
            }
            owners = {"RESUME_TEST.pdf": session_id}

            save_session_state(str(path), sessions, owners)
            restored_sessions, restored_owners = load_session_state(str(path))

            self.assertEqual(restored_sessions, sessions)
            self.assertEqual(restored_owners, owners)
            if os.name != "nt":
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_invalid_session_ids_are_rejected(self):
        self.assertTrue(valid_session_id(f"SESSION_{'F' * 32}"))
        self.assertFalse(valid_session_id("SESSION_short"))
        self.assertFalse(valid_session_id("../SESSION_TEST"))
