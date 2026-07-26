import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.mock_app import app


OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "openapi.json"
REQUIRED_PATHS = {
    "/api/v1/system/health",
    "/api/v1/system/capabilities",
    "/api/v1/session",
    "/api/v1/session/{session_id}/heartbeat",
    "/api/v1/session/{session_id}/release",
    "/api/v1/database/upload",
    "/api/v1/database/batch/{batch_id}",
    "/api/v1/task/submit",
    "/api/v1/task/stream/{task_id}",
    "/api/v1/task/result/{task_id}",
    "/api/v1/task/{task_id}",
    "/api/v1/task/retry/{task_id}",
}


def export_openapi() -> Path:
    schema = app.openapi()
    missing_paths = REQUIRED_PATHS.difference(schema.get("paths", {}))
    if missing_paths:
        raise RuntimeError(f"OpenAPI 缺少路径: {sorted(missing_paths)}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(schema, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return OUTPUT_PATH


if __name__ == "__main__":
    output = export_openapi()
    print(output)
