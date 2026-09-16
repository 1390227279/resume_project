#!/usr/bin/env python3
"""Train a fixed-manifest LoRA run for resume JSON extraction."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


TASK_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lora_smoke_test import (  # noqa: E402
    assert_all_gpus_idle,
    freeze_vision_eval,
    package_versions,
    prepare_multimodal_sample,
    sha256_file,
    trainable_parameter_report,
    write_json,
)
from loss_monitor import analyze_loss_history  # noqa: E402


DEFAULT_CONFIG = TASK_ROOT / "configs" / "pilot128_v1.yaml"
MAX_SKIPPED_OPTIMIZER_STEPS = 8
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"config must contain an object: {path}")
    return value


def resolve_task_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else TASK_ROOT / path


def compact_target(row: dict[str, Any]) -> str:
    target = row.get("target")
    if not isinstance(target, dict):
        raise RuntimeError(f"target is not an object: {row.get('sample_id')}")
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def validate_initial_adapter(config: dict[str, Any]) -> dict[str, Any] | None:
    """Validate an optional LoRA used to initialize a new training run."""
    value = config.get("paths", {}).get("init_adapter")
    if not value:
        return None
    adapter_dir = Path(str(value)).resolve()
    if not adapter_dir.is_dir():
        raise RuntimeError(f"initial adapter directory does not exist: {adapter_dir}")
    missing = [name for name in ADAPTER_FILES if not (adapter_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"initial adapter files are missing: {missing}")
    with (adapter_dir / "adapter_config.json").open(encoding="utf-8") as stream:
        adapter_config = json.load(stream)
    if str(adapter_config.get("peft_type") or "").upper() != "LORA":
        raise RuntimeError("initial adapter is not a LoRA adapter")
    lora = config["lora"]
    expected_targets = {str(value) for value in lora["target_modules"]}
    actual_targets = {str(value) for value in adapter_config.get("target_modules", [])}
    if actual_targets != expected_targets:
        raise RuntimeError(
            f"initial adapter target_modules mismatch: {sorted(actual_targets)} != "
            f"{sorted(expected_targets)}"
        )
    if int(adapter_config.get("r") or 0) != int(lora["rank"]):
        raise RuntimeError("initial adapter rank differs from the training config")
    if int(adapter_config.get("lora_alpha") or 0) != int(lora["alpha"]):
        raise RuntimeError("initial adapter alpha differs from the training config")
    configured_base = Path(config["paths"]["base_model"]).resolve()
    adapter_base_value = str(adapter_config.get("base_model_name_or_path") or "")
    if adapter_base_value:
        adapter_base = Path(adapter_base_value).resolve()
        if adapter_base != configured_base:
            raise RuntimeError(
                f"initial adapter base model mismatch: {adapter_base} != {configured_base}"
            )
    return {
        "path": str(adapter_dir),
        "adapter_config": {
            "r": int(adapter_config["r"]),
            "lora_alpha": int(adapter_config["lora_alpha"]),
            "target_modules": sorted(actual_targets),
            "base_model_name_or_path": adapter_base_value,
        },
        "sha256": {
            name: sha256_file(adapter_dir / name)
            for name in ADAPTER_FILES
        },
    }


def instruction_for_row(row: dict[str, Any], config: dict[str, Any]) -> str:
    source = str(config.get("prompt_source", "config"))
    if source == "config":
        return str(config["prompt"])
    if source == "row":
        prompt = str(row.get("prompt") or "").strip()
        if not prompt:
            raise RuntimeError(f"row prompt is empty: {row.get('sample_id')}")
        return prompt
    raise RuntimeError(f"unsupported prompt_source: {source}")


def required_nonempty_sections(config: dict[str, Any]) -> tuple[str, ...]:
    """Honor an explicit empty list instead of falling back to legacy defaults."""
    output_contract = config.get("output_contract") or {}
    selection = config.get("selection") or {}
    if "required_nonempty_sections" in output_contract:
        value = output_contract["required_nonempty_sections"]
    elif "required_nonempty_sections" in selection:
        value = selection["required_nonempty_sections"]
    else:
        value = ("work", "education", "skills")
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(name, str) and name for name in value
    ):
        raise RuntimeError("required_nonempty_sections must be an array of field names")
    return tuple(value)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_manifest_rows(
    data_path: Path,
    manifest_path: Path,
    expected_count: int,
    expected_split: str,
    config_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict):
        raise RuntimeError("training manifest must contain an object")
    if str(manifest.get("split") or "") != expected_split:
        raise RuntimeError(
            f"manifest split mismatch: {manifest.get('split')} != {expected_split}"
        )
    if int(manifest.get("sample_count") or 0) != expected_count:
        raise RuntimeError(
            f"manifest sample_count mismatch: {manifest.get('sample_count')} != {expected_count}"
        )
    if str(manifest.get("config_sha256") or "") != config_sha256:
        raise RuntimeError("manifest was created from a different config; rebuild the manifest")
    data_hash = sha256_file(data_path)
    if str(manifest.get("source_data_sha256") or "") != data_hash:
        raise RuntimeError("prepared training data changed after manifest creation")
    sample_ids = [str(value) for value in manifest.get("sample_ids", [])]
    if len(sample_ids) != expected_count or len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError(
            f"manifest requires exactly {expected_count} unique sample IDs; got {len(sample_ids)}"
        )

    requested = set(sample_ids)
    rows_by_id: dict[str, dict[str, Any]] = {}
    with data_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "")
            if sample_id in requested:
                if sample_id in rows_by_id:
                    raise RuntimeError(f"duplicate selected sample in prepared data: {sample_id}")
                if str(row.get("split") or "") != expected_split:
                    raise RuntimeError(f"selected sample has wrong split: {sample_id}")
                rows_by_id[sample_id] = row
    missing = [sample_id for sample_id in sample_ids if sample_id not in rows_by_id]
    if missing:
        raise RuntimeError(f"fixed training samples are missing: {missing[:10]}")
    return [rows_by_id[sample_id] for sample_id in sample_ids], manifest


def validate_inputs(
    config: dict[str, Any], config_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paths = config["paths"]
    selection = config["selection"]
    training = config["training"]
    data_path = resolve_task_path(paths["train_data"])
    manifest_path = resolve_task_path(paths["sample_ids"])
    dataset_root = Path(paths["dataset_root"]).resolve()
    model_path = Path(paths["base_model"]).resolve()
    initial_adapter = validate_initial_adapter(config)
    if not data_path.is_file():
        raise RuntimeError(f"prepared training data does not exist: {data_path}")
    if not manifest_path.is_file():
        raise RuntimeError(
            f"training manifest does not exist: {manifest_path}; run build_pilot_manifest.py first"
        )
    if not model_path.is_dir():
        raise RuntimeError(f"base model does not exist: {model_path}")
    expected_count = int(selection["sample_count"])
    expected_split = str(selection["split"])
    config_hash = sha256_file(config_path)
    rows, manifest = load_manifest_rows(
        data_path,
        manifest_path,
        expected_count,
        expected_split,
        config_hash,
    )
    if str(config.get("prompt_source", "config")) == "row":
        expected_prompt = str(config["prompt"]).strip()
        prompt_mismatches = [
            row["sample_id"] for row in rows
            if instruction_for_row(row, config).strip() != expected_prompt
        ]
        if prompt_mismatches:
            raise RuntimeError(f"training prompt differs from config: {prompt_mismatches[:10]}")
    if int(training["batch_size"]) != 1:
        raise RuntimeError("this trainer currently requires batch_size=1")
    if int(training["gradient_accumulation_steps"]) != 1:
        raise RuntimeError("this trainer currently requires gradient_accumulation_steps=1")
    if int(training["epochs"]) <= 0:
        raise RuntimeError("epochs must be positive")
    if int(training["max_target_tokens"]) != int(selection["max_target_tokens"]):
        raise RuntimeError("selection and training max_target_tokens must be identical")
    if int(training.get("console_log_every_steps", 1)) <= 0:
        raise RuntimeError("console_log_every_steps must be positive")
    if float(training.get("fp16_init_scale", 65536.0)) <= 0:
        raise RuntimeError("fp16_init_scale must be positive")
    save_epochs = {int(value) for value in training["save_epochs"]}
    valid_epochs = set(range(1, int(training["epochs"]) + 1))
    if not save_epochs or not save_epochs.issubset(valid_epochs):
        raise RuntimeError("save_epochs must be non-empty and inside the configured epoch range")
    missing_images = [row["image"] for row in rows if not (dataset_root / row["image"]).is_file()]
    if missing_images:
        raise RuntimeError(f"training images are missing: {missing_images[:10]}")
    required_sections = required_nonempty_sections(config)
    unknown_sections = [
        name for name in required_sections
        if any(name not in row.get("target", {}) for row in rows)
    ]
    if unknown_sections:
        raise RuntimeError(f"required sections are absent from the target contract: {unknown_sections}")
    sections = {
        name: sum(bool(row["target"][name]) for row in rows)
        for name in required_sections
    }
    if any(count == 0 for count in sections.values()):
        raise RuntimeError(f"selected samples do not cover every array section: {sections}")
    details = {
        "split": expected_split,
        "sample_count": len(rows),
        "sample_ids": [row["sample_id"] for row in rows],
        "section_nonempty_counts": sections,
        "data_sha256": sha256_file(data_path),
        "sample_manifest_sha256": sha256_file(manifest_path),
        "selection_method": manifest.get("selection_method"),
        "length_bins": manifest.get("length_bins"),
        "max_target_tokens": int(training["max_target_tokens"]),
        "fp16_init_scale": float(training.get("fp16_init_scale", 65536.0)),
        "initial_adapter": initial_adapter,
    }
    return rows, details


def load_optional_validation_inputs(
    config: dict[str, Any], config_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    validation = config.get("validation") or {}
    if not bool(validation.get("enabled", False)):
        return [], {"enabled": False}

    paths = config["paths"]
    data_path = resolve_task_path(paths["validation_data"])
    manifest_path = resolve_task_path(paths["validation_sample_ids"])
    dataset_root = Path(
        paths.get("validation_dataset_root") or paths["dataset_root"]
    ).resolve()
    if not data_path.is_file() or not manifest_path.is_file():
        raise RuntimeError("validation is enabled but validation data or manifest is missing")

    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if str(manifest.get("config_sha256") or "") != sha256_file(config_path):
        raise RuntimeError("validation manifest was created from a different config")
    sample_ids = [str(value) for value in manifest.get("sample_ids", [])]
    expected_count = int(validation["sample_count"])
    expected_split = str(validation.get("split", "validation"))
    if str(manifest.get("split") or "") != expected_split:
        raise RuntimeError("validation manifest split mismatch")
    if len(sample_ids) != expected_count or len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError("validation manifest sample IDs are not unique or have the wrong count")
    data_hash = sha256_file(data_path)
    if str(manifest.get("source_data_sha256") or "") != data_hash:
        raise RuntimeError("prepared validation data changed after manifest creation")

    requested = set(sample_ids)
    rows_by_id: dict[str, dict[str, Any]] = {}
    with data_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "")
            if sample_id in requested:
                if str(row.get("split") or "") != expected_split:
                    raise RuntimeError(f"validation sample has wrong split: {sample_id}")
                rows_by_id[sample_id] = row
    missing = [sample_id for sample_id in sample_ids if sample_id not in rows_by_id]
    if missing:
        raise RuntimeError(f"fixed validation samples are missing: {missing[:10]}")
    rows = [rows_by_id[sample_id] for sample_id in sample_ids]
    if str(config.get("prompt_source", "config")) == "row":
        expected_prompt = str(config["prompt"]).strip()
        prompt_mismatches = [
            row["sample_id"] for row in rows
            if instruction_for_row(row, config).strip() != expected_prompt
        ]
        if prompt_mismatches:
            raise RuntimeError(f"validation prompt differs from config: {prompt_mismatches[:10]}")
    missing_images = [row["image"] for row in rows if not (dataset_root / row["image"]).is_file()]
    if missing_images:
        raise RuntimeError(f"validation images are missing: {missing_images[:10]}")
    return rows, {
        "enabled": True,
        "split": expected_split,
        "sample_count": len(rows),
        "dataset_root": str(dataset_root),
        "data_sha256": data_hash,
        "sample_manifest_sha256": sha256_file(manifest_path),
        "sample_ids": sample_ids,
    }


def evaluate_validation_loss(
    *,
    model: Any,
    rows: list[dict[str, Any]],
    dataset_root: Path,
    remote_module: Any,
    tokenizer: Any,
    config: dict[str, Any],
    accelerator: Any,
    torch: Any,
) -> dict[str, Any]:
    """Calculate teacher-forced validation loss without changing model weights."""
    losses: list[float] = []
    started = time.perf_counter()
    model.eval()
    try:
        with torch.no_grad():
            for row in rows:
                batch = prepare_multimodal_sample(
                    remote_module=remote_module,
                    tokenizer=tokenizer,
                    image_path=(dataset_root / row["image"]).resolve(),
                    instruction=instruction_for_row(row, config),
                    target_text=compact_target(row),
                    config={"image": config["image"], "prompt": config["prompt_tokens"]},
                    torch=torch,
                )
                device_batch = {
                    "input_ids": batch["input_ids"].cuda(),
                    "attention_mask": batch["attention_mask"].cuda(),
                    "labels": batch["labels"].cuda(),
                    "images_seq_mask": batch["images_seq_mask"].cuda(),
                    "images_spatial_crop": batch["images_spatial_crop"],
                    "images": [(batch["images"][0][0].cuda(), batch["images"][0][1].cuda())],
                }
                with accelerator.autocast():
                    outputs = model(use_cache=False, **device_batch)
                    loss = outputs.loss
                if loss is None or not torch.isfinite(loss.detach()):
                    raise RuntimeError(f"non-finite validation loss: {loss}")
                losses.append(float(loss.detach().float().cpu()))
                del outputs, loss, device_batch, batch
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        model.train()
        freeze_vision_eval(model)
    return {
        "sample_count": len(losses),
        "mean_loss": sum(losses) / len(losses),
        "min_loss": min(losses),
        "max_loss": max(losses),
        "seconds": round(time.perf_counter() - started, 6),
    }


def save_adapter(model: Any, accelerator: Any, directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=False)
    accelerator.unwrap_model(model).save_pretrained(directory, safe_serialization=True)
    files = sorted(path for path in directory.iterdir() if path.is_file())
    return {path.name: sha256_file(path) for path in files}


def save_checkpoint(
    model: Any,
    optimizer: Any,
    accelerator: Any,
    directory: Path,
    epoch: int,
    step: int,
    config_sha256: str,
    sample_manifest_sha256: str,
    torch: Any,
) -> dict[str, Any]:
    temporary_directory = directory.with_name(f".{directory.name}.{os.getpid()}.tmp")
    adapter_hashes = save_adapter(model, accelerator, temporary_directory)
    optimizer_path = temporary_directory / "optimizer_state.pt"
    torch.save(optimizer.state_dict(), optimizer_path)
    os.chmod(optimizer_path, 0o600)
    scaler_path = temporary_directory / "scaler_state.pt"
    scaler_sha256 = None
    if accelerator.scaler is not None:
        torch.save(accelerator.scaler.state_dict(), scaler_path)
        os.chmod(scaler_path, 0o600)
        scaler_sha256 = sha256_file(scaler_path)
    state = {
        "epoch": epoch,
        "step": step,
        "config_sha256": config_sha256,
        "sample_manifest_sha256": sample_manifest_sha256,
        "optimizer_sha256": sha256_file(optimizer_path),
        "scaler_sha256": scaler_sha256,
        "adapter_sha256": adapter_hashes,
        "saved_at": utc_now(),
    }
    write_json(temporary_directory / "trainer_state.json", state)
    os.replace(temporary_directory, directory)
    return {"path": str(directory), **state}


def latest_checkpoint(output_dir: Path) -> tuple[Path, dict[str, Any]]:
    candidates: list[tuple[int, Path, dict[str, Any]]] = []
    for directory in output_dir.glob("checkpoint-epoch-*"):
        state_path = directory / "trainer_state.json"
        if not state_path.is_file():
            continue
        with state_path.open(encoding="utf-8") as stream:
            state = json.load(stream)
        candidates.append((int(state["epoch"]), directory, state))
    if not candidates:
        raise RuntimeError(f"no complete checkpoint found in {output_dir}")
    _, directory, state = max(candidates, key=lambda item: item[0])
    return directory, state


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--resume-run-dir",
        type=Path,
        default=None,
        help="Resume from the latest completed epoch checkpoint in a failed run",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    rows, input_details = validate_inputs(config, config_path)
    validation_rows, validation_details = load_optional_validation_inputs(config, config_path)
    initial_adapter_details = input_details.get("initial_adapter")
    experiment_id = str(config["experiment"]["id"])
    if args.validate_only:
        console_summary = {
            key: value for key, value in input_details.items() if key != "sample_ids"
        }
        console_summary["sample_ids_preview"] = input_details["sample_ids"][:5]
        console_summary["validation"] = {
            key: value for key, value in validation_details.items() if key != "sample_ids"
        }
        print(json.dumps(console_summary, ensure_ascii=False, indent=2))
        print("LORA_TRAINING_INPUTS_OK")
        return 0

    minimum_free_bytes = int(config["training"]["minimum_free_disk_gb"]) * 1024**3
    free_bytes = shutil.disk_usage("/root").free
    if free_bytes < minimum_free_bytes:
        raise RuntimeError(
            f"free disk space is {free_bytes / 1024**3:.2f} GiB; "
            f"at least {minimum_free_bytes / 1024**3:.2f} GiB is required"
        )
    assert_all_gpus_idle()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from accelerate import Accelerator
    from accelerate.utils import GradScalerKwargs
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    seed = int(config["experiment"]["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    accelerator = Accelerator(
        mixed_precision="fp16",
        kwargs_handlers=[
            GradScalerKwargs(
                init_scale=float(config["training"].get("fp16_init_scale", 65536.0))
            )
        ],
    )

    config_hash = sha256_file(config_path)
    trainer_script_hash = sha256_file(Path(__file__).resolve())
    resume_checkpoint = None
    resume_state = None
    if args.resume_run_dir:
        run_dir = args.resume_run_dir.resolve()
        report_path = run_dir / "report.json"
        with report_path.open(encoding="utf-8") as stream:
            report = json.load(stream)
        if report.get("status") == "succeeded":
            raise RuntimeError("training run already succeeded and cannot be resumed")
        if report.get("config_sha256") != config_hash:
            raise RuntimeError("resume config differs from the original run")
        if report.get("input", {}).get("sample_manifest_sha256") != input_details["sample_manifest_sha256"]:
            raise RuntimeError("resume sample manifest differs from the original run")
        output_dir = Path(report["output_dir"]).resolve()
        resume_checkpoint, resume_state = latest_checkpoint(output_dir)
        if resume_state["config_sha256"] != config_hash:
            raise RuntimeError("checkpoint config hash mismatch")
        if resume_state["sample_manifest_sha256"] != input_details["sample_manifest_sha256"]:
            raise RuntimeError("checkpoint sample manifest hash mismatch")
        if sha256_file(resume_checkpoint / "optimizer_state.pt") != resume_state["optimizer_sha256"]:
            raise RuntimeError("checkpoint optimizer hash mismatch")
        run_id = str(report["run_id"])
        steps_path = run_dir / datetime.now().strftime("steps_resume_%Y%m%d_%H%M%S.jsonl")
        report.setdefault("resume_history", []).append(
            {
                "resumed_at": utc_now(),
                "checkpoint": str(resume_checkpoint),
                "step_log": str(steps_path),
                "trainer_script_sha256": trainer_script_hash,
            }
        )
        report["status"] = "running"
        for key in ("error", "error_type", "traceback"):
            report.pop(key, None)
        print(
            f"RESUMING_RUN run_id={run_id} epoch={resume_state['epoch']} step={resume_state['step']}",
            flush=True,
        )
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{experiment_id}_{timestamp}"
        output_dir = resolve_task_path(config["paths"]["outputs_dir"]) / run_id
        run_dir = resolve_task_path(config["paths"]["runs_dir"]) / run_id
        steps_path = run_dir / "steps.jsonl"
        report_path = run_dir / "report.json"
        output_dir.mkdir(parents=True, exist_ok=False)
        run_dir.mkdir(parents=True, exist_ok=False)
        os.chmod(output_dir, 0o700)
        os.chmod(run_dir, 0o700)
        report = {
            "experiment_id": experiment_id,
            "run_id": run_id,
            "status": "running",
            "started_at": utc_now(),
            "config": str(config_path),
            "config_sha256": config_hash,
            "trainer_script_sha256": trainer_script_hash,
            "physical_gpu": args.device,
            "input": input_details,
            "validation_input": validation_details,
            "initial_adapter": initial_adapter_details,
            "output_dir": str(output_dir),
            "package_versions": package_versions(),
        }
    step_logs = report.setdefault("step_logs", [])
    if str(steps_path) not in step_logs:
        step_logs.append(str(steps_path))
    write_json(report_path, report)
    started = time.perf_counter()

    try:
        model_path = Path(config["paths"]["base_model"]).resolve()
        dataset_root = Path(config["paths"]["dataset_root"]).resolve()
        validation_dataset_root = Path(
            config["paths"].get("validation_dataset_root")
            or config["paths"]["dataset_root"]
        ).resolve()
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float16,
            _attn_implementation=str(config["model"]["attention_implementation"]),
        ).cuda()
        model.config.use_cache = False
        remote_module = __import__(model.__class__.__module__, fromlist=["dynamic_preprocess"])

        lora = config["lora"]
        if resume_checkpoint:
            model = PeftModel.from_pretrained(model, resume_checkpoint, is_trainable=True)
        elif initial_adapter_details:
            initial_adapter_dir = Path(initial_adapter_details["path"]).resolve()
            model = PeftModel.from_pretrained(
                model,
                initial_adapter_dir,
                is_trainable=True,
            )
            print(f"INITIAL_ADAPTER_LOADED path={initial_adapter_dir}", flush=True)
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    r=int(lora["rank"]),
                    lora_alpha=int(lora["alpha"]),
                    lora_dropout=float(lora["dropout"]),
                    bias=str(lora["bias"]),
                    target_modules=list(lora["target_modules"]),
                    task_type="CAUSAL_LM",
                ),
            )
        model.train()
        frozen_vision_modules = freeze_vision_eval(model)
        trainable_names, trainable_count, total_count = trainable_parameter_report(model)
        training = config["training"]
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
        )
        model, optimizer = accelerator.prepare(model, optimizer)
        if resume_checkpoint:
            optimizer.load_state_dict(
                torch.load(
                    resume_checkpoint / "optimizer_state.pt",
                    map_location=accelerator.device,
                    weights_only=False,
                )
            )
            scaler_path = resume_checkpoint / "scaler_state.pt"
            expected_scaler_hash = resume_state.get("scaler_sha256")
            if scaler_path.is_file() and accelerator.scaler is not None:
                if expected_scaler_hash and sha256_file(scaler_path) != expected_scaler_hash:
                    raise RuntimeError("checkpoint loss-scaler hash mismatch")
                accelerator.scaler.load_state_dict(
                    torch.load(scaler_path, map_location="cpu", weights_only=False)
                )
        torch.cuda.reset_peak_memory_stats()

        epochs = int(training["epochs"])
        save_epochs = {int(value) for value in training["save_epochs"]}
        completed_epoch = int(resume_state["epoch"]) if resume_state else 0
        step_number = int(resume_state["step"]) if resume_state else 0
        previous_training = report.get("training", {})
        epoch_summaries = [
            value
            for value in previous_training.get("epoch_summaries", [])
            if int(value["epoch"]) <= completed_epoch
        ]
        saved_checkpoints = {
            key: value
            for key, value in report.get("saved_checkpoints", {}).items()
            if int(key) <= completed_epoch
        }
        initial_loss = previous_training.get("initial_step_loss")
        final_loss = previous_training.get("final_step_loss")
        skipped_optimizer_steps = int(previous_training.get("skipped_optimizer_steps", 0))
        sample_count = len(rows)
        console_every = int(training.get("console_log_every_steps", 1))

        for epoch in range(completed_epoch + 1, epochs + 1):
            epoch_rows = list(rows)
            if bool(training["shuffle_each_epoch"]):
                random.Random(seed + epoch).shuffle(epoch_rows)
            epoch_losses: list[float] = []
            epoch_started = time.perf_counter()
            for sample_index, row in enumerate(epoch_rows, start=1):
                step_number += 1
                batch = prepare_multimodal_sample(
                    remote_module=remote_module,
                    tokenizer=tokenizer,
                    image_path=(dataset_root / row["image"]).resolve(),
                    instruction=instruction_for_row(row, config),
                    target_text=compact_target(row),
                    config={"image": config["image"], "prompt": config["prompt_tokens"]},
                    torch=torch,
                )
                if batch["target_tokens"] > int(training["max_target_tokens"]):
                    raise RuntimeError(
                        f"target exceeds limit for {row['sample_id']}: {batch['target_tokens']}"
                    )
                device_batch = {
                    "input_ids": batch["input_ids"].cuda(),
                    "attention_mask": batch["attention_mask"].cuda(),
                    "labels": batch["labels"].cuda(),
                    "images_seq_mask": batch["images_seq_mask"].cuda(),
                    "images_spatial_crop": batch["images_spatial_crop"],
                    "images": [(batch["images"][0][0].cuda(), batch["images"][0][1].cuda())],
                }
                optimizer.zero_grad(set_to_none=True)
                step_started = time.perf_counter()
                with accelerator.autocast():
                    outputs = model(use_cache=False, **device_batch)
                    loss = outputs.loss
                if loss is None or not torch.isfinite(loss.detach()):
                    raise RuntimeError(f"non-finite loss at step {step_number}: {loss}")
                accelerator.backward(loss)
                grad_norm_tensor = accelerator.clip_grad_norm_(
                    model.parameters(),
                    float(training["max_grad_norm"]),
                )
                grad_norm = float(grad_norm_tensor.detach().float().cpu())
                optimizer.step()
                optimizer_step_skipped = bool(accelerator.optimizer_step_was_skipped)
                if not math.isfinite(grad_norm) and not optimizer_step_skipped:
                    raise RuntimeError(
                        f"non-finite gradient norm was not handled by GradScaler at step {step_number}"
                    )
                if optimizer_step_skipped:
                    skipped_optimizer_steps += 1
                    print(
                        f"OPTIMIZER_STEP_SKIPPED step={step_number} id={row['sample_id']} "
                        f"grad={grad_norm} total_skipped={skipped_optimizer_steps}",
                        flush=True,
                    )
                    if skipped_optimizer_steps > MAX_SKIPPED_OPTIMIZER_STEPS:
                        raise RuntimeError(
                            "too many optimizer steps were skipped because of FP16 gradient overflow: "
                            f"{skipped_optimizer_steps}"
                        )
                loss_value = float(loss.detach().float().cpu())
                if initial_loss is None:
                    initial_loss = loss_value
                final_loss = loss_value
                epoch_losses.append(loss_value)
                step_record = {
                    "step": step_number,
                    "epoch": epoch,
                    "sample_index": sample_index,
                    "sample_count": sample_count,
                    "sample_id": row["sample_id"],
                    "loss": loss_value,
                    "gradient_norm_before_clip": grad_norm if math.isfinite(grad_norm) else None,
                    "gradient_norm_non_finite": not math.isfinite(grad_norm),
                    "optimizer_step_skipped": optimizer_step_skipped,
                    "max_grad_norm": float(training["max_grad_norm"]),
                    "prompt_tokens": batch["prompt_tokens"],
                    "target_tokens": batch["target_tokens"],
                    "total_tokens": batch["total_tokens"],
                    "seconds": round(time.perf_counter() - step_started, 6),
                    "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2),
                    "finished_at": utc_now(),
                }
                append_jsonl(steps_path, step_record)
                if sample_index == 1 or sample_index == sample_count or step_number % console_every == 0:
                    print(
                        f"epoch={epoch}/{epochs} sample={sample_index}/{sample_count} step={step_number} "
                        f"id={row['sample_id']} loss={loss_value:.6f} grad={grad_norm:.4f} "
                        f"seconds={step_record['seconds']:.2f}",
                        flush=True,
                    )
                del outputs, loss, device_batch, batch
                gc.collect()
                torch.cuda.empty_cache()

            epoch_summary = {
                "epoch": epoch,
                "mean_loss": sum(epoch_losses) / len(epoch_losses),
                "min_loss": min(epoch_losses),
                "max_loss": max(epoch_losses),
                "seconds": round(time.perf_counter() - epoch_started, 6),
            }
            if validation_rows:
                validation_summary = evaluate_validation_loss(
                    model=model,
                    rows=validation_rows,
                    dataset_root=validation_dataset_root,
                    remote_module=remote_module,
                    tokenizer=tokenizer,
                    config=config,
                    accelerator=accelerator,
                    torch=torch,
                )
                epoch_summary["validation"] = validation_summary
            epoch_summaries.append(epoch_summary)
            loss_history = [
                {
                    "epoch": value["epoch"],
                    "train_loss": value["mean_loss"],
                    "validation_loss": value["validation"]["mean_loss"],
                }
                for value in epoch_summaries
                if value.get("validation")
            ]
            loss_monitor = analyze_loss_history(
                loss_history,
                patience=int((config.get("validation") or {}).get("patience", 2)),
                min_delta=float((config.get("validation") or {}).get("min_delta", 1e-4)),
            )
            report["training"] = {
                "epochs": epochs,
                "completed_epochs": epoch,
                "steps": step_number,
                "initial_step_loss": initial_loss,
                "final_step_loss": final_loss,
                "skipped_optimizer_steps": skipped_optimizer_steps,
                "epoch_summaries": epoch_summaries,
                "loss_monitor": loss_monitor,
            }
            write_json(report_path, report)
            validation_log = (
                f" validation_loss={epoch_summary['validation']['mean_loss']:.6f}"
                if epoch_summary.get("validation") else ""
            )
            print(
                f"EPOCH_DONE epoch={epoch} mean_loss={epoch_summary['mean_loss']:.6f}"
                f"{validation_log} seconds={epoch_summary['seconds']:.2f}",
                flush=True,
            )
            if epoch in save_epochs:
                checkpoint_dir = output_dir / f"checkpoint-epoch-{epoch}"
                saved_checkpoints[str(epoch)] = save_checkpoint(
                    model,
                    optimizer,
                    accelerator,
                    checkpoint_dir,
                    epoch,
                    step_number,
                    config_hash,
                    input_details["sample_manifest_sha256"],
                    torch,
                )
                report["saved_checkpoints"] = saved_checkpoints
                write_json(report_path, report)
                print(f"ADAPTER_SAVED epoch={epoch} path={checkpoint_dir}", flush=True)

        final_adapter_dir = output_dir / "final_adapter"
        final_hashes = save_adapter(model, accelerator, final_adapter_dir)
        tokenizer.save_pretrained(final_adapter_dir)
        final_hashes.update(
            {
                path.name: sha256_file(path)
                for path in final_adapter_dir.iterdir()
                if path.is_file() and path.name not in final_hashes
            }
        )
        report.update(
            {
                "status": "succeeded",
                "finished_at": utc_now(),
                "duration_seconds": round(time.perf_counter() - started, 6),
                "gpu_name": torch.cuda.get_device_name(0),
                "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2),
                "lora": {
                    "rank": int(lora["rank"]),
                    "alpha": int(lora["alpha"]),
                    "target_modules": list(lora["target_modules"]),
                    "trainable_parameters": trainable_count,
                    "total_parameters": total_count,
                    "trainable_ratio": trainable_count / total_count,
                    "trainable_parameter_names": trainable_names,
                    "frozen_vision_modules": frozen_vision_modules,
                },
                "training": {
                    "epochs": epochs,
                    "steps": step_number,
                    "initial_step_loss": initial_loss,
                    "final_step_loss": final_loss,
                    "skipped_optimizer_steps": skipped_optimizer_steps,
                    "epoch_summaries": epoch_summaries,
                },
                "saved_checkpoints": saved_checkpoints,
                "final_adapter": {"path": str(final_adapter_dir), "sha256": final_hashes},
            }
        )
        write_json(report_path, report)
        print("LORA_TRAINING_OK", flush=True)
        print(f"final_adapter={final_adapter_dir}", flush=True)
        print(f"report={report_path}", flush=True)
        model, optimizer = accelerator.free_memory(model, optimizer)
        del model, optimizer, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        return 0
    except Exception as exception:
        report.update(
            {
                "status": "failed",
                "finished_at": utc_now(),
                "duration_seconds": round(time.perf_counter() - started, 6),
                "error_type": type(exception).__name__,
                "error": str(exception),
                "traceback": traceback.format_exc(limit=14)[-14000:],
            }
        )
        write_json(report_path, report)
        print(f"LORA_TRAINING_FAILED: {type(exception).__name__}: {exception}", file=sys.stderr)
        print(f"report={report_path}", file=sys.stderr)
        return 1
    finally:
        gc.collect()
        if "torch" in locals() and torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
