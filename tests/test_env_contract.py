from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def test_runtime_configuration_and_entry_point():
    example = (ROOT / ".env.example").read_text()
    for value in ("RESUME_MAX_FILE_SIZE_MB=10", "RESUME_MAX_FILES_PER_BATCH=20", "TASK_TIMEOUT_SECONDS=14400", "RESUME_GPU=1"):
        assert value in example
    assert "start_integrated.sh" in (ROOT / "scripts/start_all.sh").read_text()
    script = (ROOT / "scripts/start_integrated.sh").read_text()
    assert script.index("source .env") < script.index("nohup")
    ignore = (ROOT / ".gitignore").read_text()
    assert ".env\n" in ignore and "!.env.example" in ignore
