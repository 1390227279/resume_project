#!/usr/bin/env python3
"""Train a tiny fixed-sample LoRA run to validate learnability of the JSON contract."""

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


DEFAULT_CONFIG = TASK_ROOT / "configs" / "overfit8_v1.yaml"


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


def load_fixed_rows(data_path: Path, manifest_path: Path) -> list[dict[str, Any]]:
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("split") != "train":
        raise RuntimeError("overfit sample manifest must use the train split")
    sample_ids = [str(value) for value in manifest.get("sample_ids", [])]
    if len(sample_ids) != 8 or len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError("overfit experiment requires exactly 8 unique sample IDs")

    rows_by_id = {}
    with data_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "")
            if sample_id in sample_ids:
                rows_by_id[sample_id] = row
    missing = [sample_id for sample_id in sample_ids if sample_id not in rows_by_id]
    if missing:
        raise RuntimeError(f"fixed training samples are missing: {missing}")
    return [rows_by_id[sample_id] for sample_id in sample_ids]


def compact_target(row: dict[str, Any]) -> str:
    target = row.get("target")
    if not isinstance(target, dict):
        raise RuntimeError(f"target is not an object: {row.get('sample_id')}")
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def validate_inputs(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_path = resolve_task_path(config["paths"]["train_data"])
    manifest_path = resolve_task_path(config["paths"]["sample_ids"])
    dataset_root = Path(config["paths"]["dataset_root"]).resolve()
    model_path = Path(config["paths"]["base_model"]).resolve()
    rows = load_fixed_rows(data_path, manifest_path)
    training = config["training"]
    if int(training["batch_size"]) != 1:
        raise RuntimeError("this diagnostic currently requires batch_size=1")
    if int(training["gradient_accumulation_steps"]) != 1:
        raise RuntimeError("this diagnostic currently requires gradient_accumulation_steps=1")
    if int(training["epochs"]) <= 0:
        raise RuntimeError("epochs must be positive")
    save_epochs = {int(value) for value in training["save_epochs"]}
    valid_epochs = set(range(1, int(training["epochs"]) + 1))
    if not save_epochs or not save_epochs.issubset(valid_epochs):
        raise RuntimeError("save_epochs must be non-empty and inside the configured epoch range")
    if not model_path.is_dir():
        raise RuntimeError(f"base model does not exist: {model_path}")
    missing_images = [row["image"] for row in rows if not (dataset_root / row["image"]).is_file()]
    if missing_images:
        raise RuntimeError(f"training images are missing: {missing_images}")
    sections = {
        name: sum(bool(row["target"][name]) for row in rows)
        for name in ("work", "education", "skills")
    }
    if any(count == 0 for count in sections.values()):
        raise RuntimeError(f"fixed samples do not cover every array section: {sections}")
    details = {
        "sample_count": len(rows),
        "sample_ids": [row["sample_id"] for row in rows],
        "section_nonempty_counts": sections,
        "data_sha256": sha256_file(data_path),
        "sample_manifest_sha256": sha256_file(manifest_path),
    }
    return rows, details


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
    state = {
        "epoch": epoch,
        "step": step,
        "config_sha256": config_sha256,
        "sample_manifest_sha256": sample_manifest_sha256,
        "optimizer_sha256": sha256_file(optimizer_path),
        "adapter_sha256": adapter_hashes,
        "saved_at": utc_now(),
    }
    write_json(temporary_directory / "trainer_state.json", state)
    os.replace(temporary_directory, directory)
    return {"path": str(directory), **state}


def latest_checkpoint(output_dir: Path) -> tuple[Path, dict[str, Any]]:
    candidates = []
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
    rows, input_details = validate_inputs(config)
    if args.validate_only:
        print(json.dumps(input_details, ensure_ascii=False, indent=2))
        print("OVERFIT8_INPUTS_OK")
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
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    seed = int(config["experiment"]["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    accelerator = Accelerator(mixed_precision="fp16")

    config_hash = sha256_file(config_path)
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
            {"resumed_at": utc_now(), "checkpoint": str(resume_checkpoint), "step_log": str(steps_path)}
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
        run_id = f"{config['experiment']['id']}_{timestamp}"
        output_dir = resolve_task_path(config["paths"]["outputs_dir"]) / run_id
        run_dir = resolve_task_path(config["paths"]["runs_dir"]) / run_id
        steps_path = run_dir / "steps.jsonl"
        report_path = run_dir / "report.json"
        output_dir.mkdir(parents=True, exist_ok=False)
        run_dir.mkdir(parents=True, exist_ok=False)
        os.chmod(output_dir, 0o700)
        os.chmod(run_dir, 0o700)
        report = {
            "experiment_id": config["experiment"]["id"],
            "run_id": run_id,
            "status": "running",
            "started_at": utc_now(),
            "config": str(config_path),
            "config_sha256": config_hash,
            "physical_gpu": args.device,
            "input": input_details,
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
        torch.cuda.reset_peak_memory_stats()

        epochs = int(training["epochs"])
        save_epochs = {int(value) for value in training["save_epochs"]}
        if not save_epochs.issubset(set(range(1, epochs + 1))):
            raise RuntimeError("save_epochs must fall inside the configured epoch range")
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

        for epoch in range(completed_epoch + 1, epochs + 1):
            epoch_rows = list(rows)
            if bool(training["shuffle_each_epoch"]):
                random.Random(seed + epoch).shuffle(epoch_rows)
            epoch_losses = []
            epoch_started = time.perf_counter()
            for sample_index, row in enumerate(epoch_rows, start=1):
                step_number += 1
                batch = prepare_multimodal_sample(
                    remote_module=remote_module,
                    tokenizer=tokenizer,
                    image_path=(dataset_root / row["image"]).resolve(),
                    instruction=str(config["prompt"]),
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
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"non-finite gradient norm at step {step_number}")
                optimizer.step()
                loss_value = float(loss.detach().float().cpu())
                if initial_loss is None:
                    initial_loss = loss_value
                final_loss = loss_value
                epoch_losses.append(loss_value)
                step_record = {
                    "step": step_number,
                    "epoch": epoch,
                    "sample_index": sample_index,
                    "sample_id": row["sample_id"],
                    "loss": loss_value,
                    "gradient_norm_before_clip": grad_norm,
                    "max_grad_norm": float(training["max_grad_norm"]),
                    "prompt_tokens": batch["prompt_tokens"],
                    "target_tokens": batch["target_tokens"],
                    "total_tokens": batch["total_tokens"],
                    "seconds": round(time.perf_counter() - step_started, 6),
                    "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2),
                    "finished_at": utc_now(),
                }
                append_jsonl(steps_path, step_record)
                print(
                    f"epoch={epoch}/{epochs} sample={sample_index}/8 step={step_number} "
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
            epoch_summaries.append(epoch_summary)
            report["training"] = {
                "epochs": epochs,
                "completed_epochs": epoch,
                "steps": step_number,
                "initial_step_loss": initial_loss,
                "final_step_loss": final_loss,
                "epoch_summaries": epoch_summaries,
            }
            write_json(report_path, report)
            print(
                f"EPOCH_DONE epoch={epoch} mean_loss={epoch_summary['mean_loss']:.6f} "
                f"seconds={epoch_summary['seconds']:.2f}",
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
                    "epoch_summaries": epoch_summaries,
                },
                "saved_checkpoints": saved_checkpoints,
                "final_adapter": {"path": str(final_adapter_dir), "sha256": final_hashes},
            }
        )
        write_json(report_path, report)
        print("OVERFIT8_TRAINING_OK", flush=True)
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
        print(f"OVERFIT8_TRAINING_FAILED: {type(exception).__name__}: {exception}", file=sys.stderr)
        print(f"report={report_path}", file=sys.stderr)
        return 1
    finally:
        gc.collect()
        if "torch" in locals() and torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
