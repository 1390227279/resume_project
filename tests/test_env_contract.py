import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EnvironmentContractTests(unittest.TestCase):
    def test_example_contains_supported_runtime_settings(self):
        example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")

        self.assertIn("RESUME_MAX_FILE_SIZE_MB=10", example)
        self.assertIn("RESUME_MAX_FILES_PER_BATCH=20", example)
        self.assertIn("TASK_TIMEOUT_SECONDS=900", example)
        self.assertIn("RESUME_MAX_CONCURRENT_TASKS=1", example)
        self.assertIn("RESUME_MAX_QUEUED_TASKS=10", example)
        self.assertIn("RESUME_MAX_PERSISTED_TASKS=200", example)
        self.assertIn("RESUME_OCR_MODEL=deepseek-ocr", example)
        self.assertIn("RESUME_QWEN_MAX_INPUT_TOKENS=6144", example)
        self.assertNotIn("\nRESUME_OCR_ADAPTER_MANIFEST=", example)

    def test_start_script_loads_project_env_before_starting_services(self):
        script = (PROJECT_ROOT / "scripts" / "start_all.sh").read_text(
            encoding="utf-8"
        )

        load_position = script.index('source "$ENV_FILE"')
        service_position = script.index("docker ps --format")
        self.assertLess(load_position, service_position)

    def test_real_env_is_ignored_but_example_is_tracked(self):
        gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")

        self.assertIn(".env\n", gitignore)
        self.assertIn("!.env.example", gitignore)


if __name__ == "__main__":
    unittest.main()
