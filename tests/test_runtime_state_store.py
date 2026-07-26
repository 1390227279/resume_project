import os
import tempfile
import unittest
from pathlib import Path

from src.api.runtime_state_store import (
    load_runtime_state,
    save_runtime_state,
)


class RuntimeStateStoreTestCase(unittest.TestCase):
    def test_state_survives_restart_and_uses_private_permissions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runtime_state.json"
            tasks = {
                "TASK_TEST": {
                    "status": "succeeded",
                    "created_at": "2026-07-26T00:00:00Z",
                }
            }
            batches = {
                "BATCH_TEST": {
                    "status": "failed",
                    "total": 1,
                }
            }

            save_runtime_state(str(path), tasks, batches)
            restored_tasks, restored_batches = load_runtime_state(str(path))

            self.assertEqual(restored_tasks, tasks)
            self.assertEqual(restored_batches, batches)
            if os.name != "nt":
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_only_latest_tasks_are_persisted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runtime_state.json"
            tasks = {
                "TASK_OLD": {
                    "status": "failed",
                    "created_at": "2026-07-25T00:00:00Z",
                },
                "TASK_NEW": {
                    "status": "succeeded",
                    "created_at": "2026-07-26T00:00:00Z",
                },
            }

            save_runtime_state(str(path), tasks, {}, max_tasks=1)
            restored_tasks, _ = load_runtime_state(str(path))

            self.assertEqual(set(restored_tasks), {"TASK_NEW"})
