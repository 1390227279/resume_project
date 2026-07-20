import argparse
import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.stage2_vision.adapter_contract import (
    load_adapter_manifest,
    verify_adapter_artifacts,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="校验 OCR adapter 交付清单与文件")
    parser.add_argument("manifest", help="adapter_manifest.json 路径")
    parser.add_argument(
        "--artifact-root",
        help="交付文件根目录；默认使用 manifest 所在目录",
    )
    args = parser.parse_args()

    try:
        manifest = load_adapter_manifest(args.manifest)
        artifact_root = args.artifact_root or os.path.dirname(
            os.path.abspath(args.manifest)
        )
        verify_adapter_artifacts(manifest, artifact_root)
    except Exception as error:
        print("ADAPTER_MANIFEST_INVALID")
        print("error_type=" + type(error).__name__)
        return 1

    print("adapter_id=" + manifest.adapter_id)
    print("runtime_model=" + manifest.runtime_model)
    print("training_steps=" + str(manifest.training_steps))
    print("ADAPTER_MANIFEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
