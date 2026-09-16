#!/usr/bin/env python3
"""Run a small, fixed-sample structured-prompt comparison sequentially."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


TASK_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = TASK_ROOT / "scripts" / "evaluate_baseline.py"
DEFAULT_EXPERIMENT_CONFIG = TASK_ROOT / "configs" / "prompt_experiments.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"config must contain an object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def assert_all_gpus_idle() -> None:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    active = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if active:
        raise RuntimeError(
            "GPU compute processes are already running; prompt comparison did not start:\n"
            + "\n".join(active)
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENT_CONFIG)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    experiment = config["experiment"]
    experiment_id = str(experiment["id"])
    split = str(experiment["split"])
    limit = int(experiment["sample_limit"])
    profiles = list(experiment["profiles"])
    if limit <= 0:
        raise RuntimeError("sample_limit must be positive")
    if not profiles:
        raise RuntimeError("experiment has no prompt profiles")

    assert_all_gpus_idle()
    comparison_dir = TASK_ROOT / "runs" / experiment_id
    comparison_path = comparison_dir / "comparison.json"
    rows = []

    for index, profile in enumerate(profiles, start=1):
        assert_all_gpus_idle()
        run_name = f"{experiment_id}_{profile}_{limit}"
        print(f"PROMPT_PROFILE_START {index}/{len(profiles)} profile={profile}", flush=True)
        command = [
            sys.executable,
            "-u",
            str(EVALUATOR),
            "--split",
            split,
            "--limit",
            str(limit),
            "--device",
            str(args.device),
            "--run-name",
            run_name,
            "--prompt-config",
            str(config_path),
            "--prompt-profile",
            str(profile),
        ]
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                f"prompt profile failed: {profile}, exit_code={completed.returncode}"
            )
        summary_path = TASK_ROOT / "runs" / run_name / "summary.json"
        with summary_path.open(encoding="utf-8") as stream:
            summary = json.load(stream)
        rows.append(
            {
                "profile": profile,
                "sample_count": summary.get("sample_count"),
                "json_parse_rate": summary.get("json_parse_rate"),
                "schema_valid_rate": summary.get("schema_valid_rate"),
                "complete_success_rate": summary.get("complete_success_rate"),
                "empty_output_rate": summary.get("empty_output_rate"),
                "truncation_rate": summary.get("truncation_rate"),
                "latency_seconds_mean": summary.get("latency_seconds_mean"),
                "run_dir": str(summary_path.parent),
            }
        )
        print(f"PROMPT_PROFILE_DONE profile={profile}", flush=True)

    result = {
        "experiment_id": experiment_id,
        "finished_at": utc_now(),
        "split": split,
        "sample_limit": limit,
        "same_samples_for_every_profile": True,
        "profiles": rows,
    }
    write_json(comparison_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print("PROMPT_COMPARISON_OK", flush=True)
    print(f"comparison={comparison_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
