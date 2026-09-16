#!/usr/bin/env python3
"""Run exactly one LoRA optimizer step, save the adapter, then reload it on CPU.

This is a compatibility test, not a training run. It deliberately selects the
shortest JSON target in the prepared training split and refuses to start when
any GPU compute process is already present.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = TASK_ROOT / "configs" / "lora_smoke.yaml"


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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp, 0o600)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions() -> dict[str, str]:
    names = ("torch", "transformers", "peft", "accelerate", "safetensors", "PyYAML")
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def assert_all_gpus_idle() -> None:
    command = [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    active = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if active:
        details = "\n".join(active)
        raise RuntimeError(
            "GPU compute processes are already running; the smoke test did not start:\n"
            f"{details}"
        )


def compact_target(row: dict[str, Any]) -> str:
    target = row.get("target")
    if not isinstance(target, dict):
        raise RuntimeError(f"sample has no object target: {row.get('sample_id')}")
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def select_shortest_sample(path: Path, tokenizer: Any, max_target_tokens: int) -> tuple[dict[str, Any], str, int]:
    best: tuple[int, dict[str, Any], str] | None = None
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            target_text = compact_target(row)
            token_count = len(tokenizer.encode(target_text, add_special_tokens=False)) + 1
            if token_count > max_target_tokens:
                continue
            if best is None or token_count < best[0]:
                row["_prepared_line_number"] = line_number
                best = (token_count, row, target_text)
    if best is None:
        raise RuntimeError(
            f"no training target fits max_target_tokens={max_target_tokens}: {path}"
        )
    return best[1], best[2], best[0]


def prepare_multimodal_sample(
    *,
    remote_module: Any,
    tokenizer: Any,
    image_path: Path,
    instruction: str,
    target_text: str,
    config: dict[str, Any],
    torch: Any,
) -> dict[str, Any]:
    from PIL import Image, ImageOps

    image_config = config["image"]
    prompt_config = config["prompt"]
    base_size = int(image_config["base_size"])
    image_size = int(image_config["image_size"])
    patch_size = int(image_config["patch_size"])
    downsample_ratio = int(image_config["downsample_ratio"])
    crop_mode = bool(image_config["crop_mode"])
    image_token = str(prompt_config["image_token"])
    image_token_id = int(prompt_config["image_token_id"])
    bos_token_id = int(prompt_config["bos_token_id"])
    eos_token_id = int(prompt_config["eos_token_id"])

    prompt = f"{image_token}\n{instruction.strip()}"
    image = Image.open(image_path).convert("RGB")
    image_transform = remote_module.BasicImageTransform(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        normalize=True,
    )

    tokenized: list[int] = []
    image_mask: list[bool] = []
    global_views = []
    local_views = []
    spatial_crops = []
    text_splits = prompt.split(image_token)
    images = [image]

    for text_part, current_image in zip(text_splits, images):
        text_ids = tokenizer.encode(text_part, add_special_tokens=False)
        tokenized.extend(text_ids)
        image_mask.extend([False] * len(text_ids))

        if crop_mode:
            if current_image.width <= image_size and current_image.height <= image_size:
                crop_ratio = (1, 1)
                local_images = []
            else:
                local_images, crop_ratio = remote_module.dynamic_preprocess(
                    current_image,
                    image_size=image_size,
                )
            global_view = ImageOps.pad(
                current_image,
                (base_size, base_size),
                color=tuple(int(value * 255) for value in image_transform.mean),
            )
            global_views.append(image_transform(global_view).to(torch.float16))
            width_crops, height_crops = int(crop_ratio[0]), int(crop_ratio[1])
            spatial_crops.append([width_crops, height_crops])
            if width_crops > 1 or height_crops > 1:
                local_views.extend(
                    image_transform(item).to(torch.float16) for item in local_images
                )

            queries = math.ceil((image_size // patch_size) / downsample_ratio)
            base_queries = math.ceil((base_size // patch_size) / downsample_ratio)
            image_ids = ([image_token_id] * base_queries + [image_token_id]) * base_queries
            image_ids += [image_token_id]
            if width_crops > 1 or height_crops > 1:
                image_ids += (
                    [image_token_id] * (queries * width_crops) + [image_token_id]
                ) * (queries * height_crops)
        else:
            resized = current_image.resize((image_size, image_size))
            global_view = ImageOps.pad(
                resized,
                (image_size, image_size),
                color=tuple(int(value * 255) for value in image_transform.mean),
            )
            global_views.append(image_transform(global_view).to(torch.float16))
            spatial_crops.append([1, 1])
            queries = math.ceil((image_size // patch_size) / downsample_ratio)
            image_ids = ([image_token_id] * queries + [image_token_id]) * queries
            image_ids += [image_token_id]

        tokenized.extend(image_ids)
        image_mask.extend([True] * len(image_ids))

    final_text_ids = tokenizer.encode(text_splits[-1], add_special_tokens=False)
    tokenized.extend(final_text_ids)
    image_mask.extend([False] * len(final_text_ids))
    tokenized = [bos_token_id] + tokenized
    image_mask = [False] + image_mask

    prompt_token_count = len(tokenized)
    target_ids = tokenizer.encode(target_text, add_special_tokens=False) + [eos_token_id]
    input_ids = tokenized + target_ids
    labels = [-100] * prompt_token_count + target_ids
    image_mask += [False] * len(target_ids)

    if len(input_ids) != len(labels) or len(input_ids) != len(image_mask):
        raise RuntimeError("input, label, and image-mask lengths differ")
    if sum(value != -100 for value in labels) != len(target_ids):
        raise RuntimeError("label masking is not target-only")

    images_ori = torch.stack(global_views, dim=0)
    images_crop = (
        torch.stack(local_views, dim=0)
        if local_views
        else torch.zeros((1, 3, base_size, base_size), dtype=torch.float16)
    )
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long),
        "labels": torch.tensor([labels], dtype=torch.long),
        "images_seq_mask": torch.tensor([image_mask], dtype=torch.bool),
        "images_spatial_crop": torch.tensor(spatial_crops, dtype=torch.long),
        "images": [(images_crop, images_ori)],
        "prompt_tokens": prompt_token_count,
        "target_tokens": len(target_ids),
        "total_tokens": len(input_ids),
        "local_image_count": len(local_views),
        "global_image_count": len(global_views),
        "crop_shape": spatial_crops,
    }


def freeze_vision_eval(model: Any) -> list[str]:
    frozen = []
    for name, module in model.named_modules():
        if name.endswith(("sam_model", "vision_model", "projector")):
            module.eval()
            frozen.append(name)
    return sorted(set(frozen))


def trainable_parameter_report(model: Any) -> tuple[list[str], int, int]:
    trainable_names = []
    trainable_count = 0
    total_count = 0
    for name, parameter in model.named_parameters():
        total_count += parameter.numel()
        if parameter.requires_grad:
            trainable_names.append(name)
            trainable_count += parameter.numel()
    if not trainable_names:
        raise RuntimeError("LoRA created no trainable parameters")
    allowed = re.compile(r"\.self_attn\.(q_proj|v_proj)\.lora_[AB]\.default\.weight$")
    unexpected = [name for name in trainable_names if allowed.search(name) is None]
    if unexpected:
        raise RuntimeError(f"unexpected trainable parameters: {unexpected[:20]}")
    return trainable_names, trainable_count, total_count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    assert_all_gpus_idle()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from accelerate import Accelerator
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    random.seed(int(config["experiment"]["seed"]))
    torch.manual_seed(int(config["experiment"]["seed"]))
    torch.cuda.manual_seed_all(int(config["experiment"]["seed"]))
    accelerator = Accelerator(mixed_precision="fp16")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{config['experiment']['id']}_{timestamp}"
    output_dir = resolve_task_path(config["paths"]["outputs_dir"]) / run_id
    adapter_dir = output_dir / "adapter"
    run_dir = resolve_task_path(config["paths"]["runs_dir"]) / run_id
    report_path = run_dir / "report.json"
    output_dir.mkdir(parents=True, exist_ok=False)
    run_dir.mkdir(parents=True, exist_ok=False)
    os.chmod(output_dir, 0o700)
    os.chmod(run_dir, 0o700)

    report: dict[str, Any] = {
        "experiment_id": config["experiment"]["id"],
        "run_id": run_id,
        "status": "running",
        "started_at": utc_now(),
        "config": str(config_path),
        "physical_gpu": args.device,
        "gpu_name": torch.cuda.get_device_name(0),
        "package_versions": package_versions(),
        "adapter_dir": str(adapter_dir),
    }
    write_json(report_path, report)
    started = time.perf_counter()

    try:
        model_path = Path(config["paths"]["base_model"]).resolve()
        dataset_root = Path(config["paths"]["dataset_root"]).resolve()
        train_path = resolve_task_path(config["paths"]["train_data"])
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=bool(config["model"]["local_files_only"]),
        )
        row, target_text, target_tokens = select_shortest_sample(
            train_path,
            tokenizer,
            int(config["sample"]["max_target_tokens"]),
        )
        image_path = (dataset_root / row["image"]).resolve()
        if not image_path.is_file():
            raise RuntimeError(f"sample image does not exist: {image_path}")

        print(
            f"selected_sample={row['sample_id']} line={row['_prepared_line_number']} "
            f"target_tokens={target_tokens}"
        )
        print(f"loading_base_model={model_path}")
        base_model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=bool(config["model"]["local_files_only"]),
            use_safetensors=True,
            torch_dtype=torch.float16,
            _attn_implementation=str(config["model"]["attention_implementation"]),
        ).cuda()
        base_model.config.use_cache = False
        remote_module = importlib.import_module(base_model.__class__.__module__)
        batch = prepare_multimodal_sample(
            remote_module=remote_module,
            tokenizer=tokenizer,
            image_path=image_path,
            instruction=str(row["prompt"]),
            target_text=target_text,
            config=config,
            torch=torch,
        )

        lora_config = config["lora"]
        peft_config = LoraConfig(
            r=int(lora_config["rank"]),
            lora_alpha=int(lora_config["alpha"]),
            lora_dropout=float(lora_config["dropout"]),
            bias=str(lora_config["bias"]),
            target_modules=list(lora_config["target_modules"]),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, peft_config)
        model.train()
        frozen_vision_modules = freeze_vision_eval(model)
        trainable_names, trainable_count, total_count = trainable_parameter_report(model)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=float(config["optimizer"]["learning_rate"]),
            weight_decay=float(config["optimizer"]["weight_decay"]),
        )
        model, optimizer = accelerator.prepare(model, optimizer)
        snapshots = {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

        device_batch = {
            "input_ids": batch["input_ids"].cuda(),
            "attention_mask": batch["attention_mask"].cuda(),
            "labels": batch["labels"].cuda(),
            "images_seq_mask": batch["images_seq_mask"].cuda(),
            "images_spatial_crop": batch["images_spatial_crop"],
            "images": [
                (batch["images"][0][0].cuda(), batch["images"][0][1].cuda())
            ],
        }
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        with accelerator.autocast():
            outputs = model(use_cache=False, **device_batch)
            loss = outputs.loss
        if loss is None or not torch.isfinite(loss.detach()):
            raise RuntimeError(f"loss is not finite: {loss}")
        loss_value = float(loss.detach().cpu())
        accelerator.backward(loss)

        squared_grad_norm = 0.0
        nonzero_grad_parameters = 0
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.grad is not None:
                gradient = parameter.grad.detach().float()
                if not torch.isfinite(gradient).all():
                    raise RuntimeError("a LoRA gradient contains NaN or Inf")
                squared_grad_norm += float(torch.sum(gradient * gradient).item())
                if torch.count_nonzero(gradient).item() > 0:
                    nonzero_grad_parameters += 1
        grad_norm = math.sqrt(squared_grad_norm)
        if grad_norm <= 0 or nonzero_grad_parameters <= 0:
            raise RuntimeError("LoRA gradients are all zero")

        optimizer.step()
        changed_names = []
        for name, parameter in model.named_parameters():
            if name in snapshots and not torch.equal(snapshots[name], parameter.detach().cpu()):
                changed_names.append(name)
        if not changed_names:
            raise RuntimeError("optimizer step did not change any LoRA parameter")

        adapter_dir.mkdir(parents=True, exist_ok=False)
        accelerator.unwrap_model(model).save_pretrained(
            adapter_dir,
            safe_serialization=True,
        )
        tokenizer.save_pretrained(adapter_dir)
        adapter_files = sorted(path for path in adapter_dir.iterdir() if path.is_file())
        adapter_hashes = {path.name: sha256_file(path) for path in adapter_files}
        peak_memory_mb = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2)

        model, optimizer = accelerator.free_memory(model, optimizer)
        del outputs, loss, optimizer, device_batch, model, base_model
        gc.collect()
        torch.cuda.empty_cache()

        print("reloading_adapter_on_cpu=true")
        reload_base = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float16,
            _attn_implementation=str(config["model"]["attention_implementation"]),
        )
        reloaded_model = PeftModel.from_pretrained(
            reload_base,
            adapter_dir,
            is_trainable=False,
        )
        reloaded_adapter_parameters = [
            name for name, _ in reloaded_model.named_parameters() if "lora_" in name
        ]
        if not reloaded_adapter_parameters:
            raise RuntimeError("saved adapter reloaded without LoRA parameters")

        report.update(
            {
                "status": "succeeded",
                "finished_at": utc_now(),
                "duration_seconds": round(time.perf_counter() - started, 6),
                "sample": {
                    "sample_id": row["sample_id"],
                    "resume_id": row["resume_id"],
                    "prepared_line_number": row["_prepared_line_number"],
                    "image": row["image"],
                    "prompt_tokens": batch["prompt_tokens"],
                    "target_tokens": batch["target_tokens"],
                    "total_tokens": batch["total_tokens"],
                    "global_image_count": batch["global_image_count"],
                    "local_image_count": batch["local_image_count"],
                    "crop_shape": batch["crop_shape"],
                },
                "lora": {
                    "rank": int(lora_config["rank"]),
                    "alpha": int(lora_config["alpha"]),
                    "target_modules": list(lora_config["target_modules"]),
                    "trainable_parameters": trainable_count,
                    "total_parameters": total_count,
                    "trainable_ratio": trainable_count / total_count,
                    "trainable_parameter_names": trainable_names,
                    "frozen_vision_modules": frozen_vision_modules,
                },
                "optimizer_step": {
                    "loss": loss_value,
                    "gradient_norm": grad_norm,
                    "nonzero_gradient_parameters": nonzero_grad_parameters,
                    "changed_parameter_count": len(changed_names),
                    "changed_parameter_names": changed_names,
                },
                "peak_gpu_memory_mb": peak_memory_mb,
                "accelerate_device": str(accelerator.device),
                "adapter_files_sha256": adapter_hashes,
                "reload": {
                    "device": "cpu",
                    "adapter_parameter_count": len(reloaded_adapter_parameters),
                    "succeeded": True,
                },
            }
        )
        del reloaded_model, reload_base
        gc.collect()
        write_json(report_path, report)
        print("LORA_SMOKE_OK")
        print(f"adapter_dir={adapter_dir}")
        print(f"report={report_path}")
        return 0
    except Exception as exception:
        report.update(
            {
                "status": "failed",
                "finished_at": utc_now(),
                "duration_seconds": round(time.perf_counter() - started, 6),
                "error_type": type(exception).__name__,
                "error": str(exception),
                "traceback": traceback.format_exc(limit=12)[-12000:],
            }
        )
        write_json(report_path, report)
        print(f"LORA_SMOKE_FAILED: {type(exception).__name__}: {exception}", file=sys.stderr)
        print(f"report={report_path}", file=sys.stderr)
        return 1
    finally:
        gc.collect()
        if "torch" in locals() and torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
