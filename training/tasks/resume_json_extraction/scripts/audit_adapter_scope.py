#!/usr/bin/env python3
"""Audit a PEFT adapter and prove whether it contains visual-encoder weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from safetensors import safe_open


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    adapter_dir = args.adapter_dir.resolve()
    weights = adapter_dir / "adapter_model.safetensors"
    config_path = adapter_dir / "adapter_config.json"
    with safe_open(weights, framework="pt", device="cpu") as stream:
        keys = sorted(stream.keys())
    visual_markers = ("vision", "visual", "image_encoder", "vision_model")
    visual_keys = [key for key in keys if any(marker in key.casefold() for marker in visual_markers)]
    language_keys = [key for key in keys if key not in visual_keys]
    report: dict[str, Any] = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "adapter_dir": str(adapter_dir),
        "adapter_config_sha256": sha256_file(config_path),
        "adapter_weights_sha256": sha256_file(weights),
        "weight_key_count": len(keys),
        "visual_weight_key_count": len(visual_keys),
        "language_weight_key_count": len(language_keys),
        "visual_encoder_adapter_free": not visual_keys,
        "visual_weight_keys": visual_keys,
        "adapter_weight_keys": keys,
    }
    output = args.output.resolve()
    if output.exists() and not args.force:
        raise RuntimeError(f"output exists; pass --force: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temp, 0o600)
    os.replace(temp, output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("ADAPTER_SCOPE_AUDIT_OK" if not visual_keys else "ADAPTER_SCOPE_AUDIT_FAILED")
    return 0 if not visual_keys else 2


if __name__ == "__main__":
    raise SystemExit(main())
