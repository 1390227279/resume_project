#!/usr/bin/env python3
"""Continue Qwen V3-2500 LoRA training from the completed epoch-1 adapter.

The public training target intentionally keeps the five fields accepted by the
current backend. ``must_have_evidence_status`` remains audit metadata until the
inference contract is explicitly upgraded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import qwen_matching_pilot as pilot


TASK = Path("/root/resume/training/tasks/resume_jd_scoring")
DATA = Path("/root/resume/data/qwen_matching_teacher_v2/training_corpus/all_generated_v3_2500")
MODEL = Path("/root/resume/models/qwen-7b-chat")
INITIAL_ADAPTER = TASK / "runs/qwen_matching_v3_2500_trial_20261009_062851/best_adapter"
PUBLIC_FIELDS = {"overall_score", "radar_dimensions", "pros", "cons", "advice"}
SEED = 20260926


def read_split(path: Path, expected_count: int, split: str, weights: dict[str, float]) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != expected_count:
        raise ValueError(f"{split}: expected {expected_count} rows, got {len(rows)}")
    ids = [row.get("pair_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{split}: missing or duplicate pair IDs")
    for row in rows:
        if row.get("split") != split or row.get("input_mode") != "structured_json":
            raise ValueError(f"{row.get('pair_id')}: wrong split or input mode")
        status = (row.get("audit") or {}).get("review_status")
        if status not in {"unreviewed", "ai_reviewed", "rejected"}:
            raise ValueError(f"{row['pair_id']}: invalid review status {status}")
        
        weight = weights.get(row['pair_id'])
        if weight is None:
            raise ValueError(f"{row['pair_id']}: missing sample weight")
        if not (0.0 <= weight <= 1.0):
            raise ValueError(f"{row['pair_id']}: invalid weight {weight}")
            
        if status == "rejected" and weight > 0.1:
            raise ValueError(f"{row['pair_id']}: rejected sample must have weight <= 0.1, got {weight}")
            
        row["sample_weight"] = weight
        source = row.get("input") or {}
        target = (row.get("target") or {}).get("ai_evaluation") or {}
        if not isinstance(source.get("jd_text"), str) or not isinstance(source.get("resume_json"), dict):
            raise ValueError(f"{row['pair_id']}: invalid JD or resume")
        if not PUBLIC_FIELDS.issubset(target):
            raise ValueError(f"{row['pair_id']}: missing public target fields")
        public_target = {name: target[name] for name in ("overall_score", "radar_dimensions", "pros", "cons", "advice")}
        if not pilot.validate_prediction(public_target):
            raise ValueError(f"{row['pair_id']}: invalid public target")
        if target.get("must_have_evidence_status") not in {"evidenced", "needs_verification"}:
            raise ValueError(f"{row['pair_id']}: missing evidence status")
        row["target"]["ai_evaluation"] = public_target
    return rows


def load_data(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    weights = {}
    with (args.data / "sample_weights.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            w_row = json.loads(line)
            weights[w_row["pair_id"]] = float(w_row["sample_weight"])
            
    train = read_split(args.data / "train.jsonl", args.expected_train_count, "train", weights)
    validation = read_split(args.data / "validation.jsonl", args.expected_validation_count, "validation", weights)
    
    # Check weight coverage exactly
    all_pairs = {r["pair_id"] for r in train} | {r["pair_id"] for r in validation}
    if set(weights.keys()) != all_pairs:
        raise ValueError("sample_weights.jsonl pair_ids do not exactly match train + validation pairs")

    if {r["pair_id"] for r in train} & {r["pair_id"] for r in validation}:
        raise ValueError("train/validation pair overlap")
    if {r["jd_id"] for r in train} & {r["jd_id"] for r in validation}:
        raise ValueError("train/validation JD overlap")
    if {r["resume_id"] for r in train} & {r["resume_id"] for r in validation}:
        raise ValueError("train/validation resume overlap")
    return train, validation


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode(rows: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    encoded = pilot.tokenize_rows(rows, tokenizer)
    # copy over weights
    weight_map = {r["pair_id"]: r["sample_weight"] for r in rows}
    for e in encoded:
        e["sample_weight"] = weight_map[e["pair_id"]]
    return encoded


def checks(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any, list[dict[str, Any]], list[dict[str, Any]]]:
    if args.initial_adapter:
        required = [args.initial_adapter / "adapter_config.json", args.initial_adapter / "adapter_model.safetensors"]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise ValueError(f"initial adapter is incomplete: {missing}")
        adapter_config = json.loads(required[0].read_text(encoding="utf-8"))
        configured_base = Path(adapter_config.get("base_model_name_or_path", ""))
        if configured_base.resolve() != args.model.resolve():
            raise ValueError(f"initial adapter base mismatch: {configured_base} != {args.model}")
    train, validation = load_data(args)
    tokenizer = pilot.load_tokenizer(args.model)
    encoded_train = encode(train, tokenizer)
    encoded_validation = encode(validation, tokenizer)
    oversized = [(x["pair_id"], x["sequence_tokens"]) for x in encoded_train + encoded_validation
                 if x["sequence_tokens"] > args.max_sequence_tokens]
    if oversized:
        raise ValueError(f"Refusing to truncate {len(oversized)} rows above {args.max_sequence_tokens}: {oversized}")
    return train, validation, tokenizer, encoded_train, encoded_validation


def metadata(args: argparse.Namespace, train: list[dict[str, Any]], validation: list[dict[str, Any]],
             encoded_train: list[dict[str, Any]], encoded_validation: list[dict[str, Any]]) -> dict[str, Any]:
    all_samples = encoded_train + encoded_validation
    return {
        "experiment": args.experiment_id,
        "model": str(args.model.resolve()),
        "train_sha256": sha256(args.data / "train.jsonl"),
        "validation_sha256": sha256(args.data / "validation.jsonl"),
        "train_count": len(train), "validation_count": len(validation),
        "train_jds": dict(Counter(r["jd_id"] for r in train)),
        "validation_jds": dict(Counter(r["jd_id"] for r in validation)),
        "token_length_min": min(x["sequence_tokens"] for x in all_samples),
        "token_length_max": max(x["sequence_tokens"] for x in all_samples),
        "token_length_by_pair": {x["pair_id"]: x["sequence_tokens"] for x in all_samples},
        "public_target_fields": sorted(PUBLIC_FIELDS),
        "excluded_from_target": ["must_have_evidence_status"],
        "review_caveat": "Teacher-generated labels; independent human review is not confirmed",
        "review_status_counts": dict(Counter((r.get("audit") or {}).get("review_status") for r in train + validation)),
        "sample_weight_counts": dict(Counter(str(r["sample_weight"]) for r in train + validation)),
        "sample_weight_coverage": len(train) + len(validation),
        "initial_adapter": str(args.initial_adapter.resolve()) if args.initial_adapter else None,
        "initial_adapter_config_sha256": sha256(args.initial_adapter / "adapter_config.json") if args.initial_adapter else None,
        "initial_adapter_model_sha256": sha256(args.initial_adapter / "adapter_model.safetensors") if args.initial_adapter else None,
    }


def prepare(args: argparse.Namespace) -> None:
    train, validation, _, encoded_train, encoded_validation = checks(args)
    report = metadata(args, train, validation, encoded_train, encoded_validation)
    pilot.write_json(args.report, report)
    print(json.dumps({key: value for key, value in report.items() if key != "token_length_by_pair"}, ensure_ascii=False, indent=2))
    print(f"PREFLIGHT_OK report={args.report}", flush=True)


def one_loss(model: Any, sample: dict[str, Any], torch: Any, device: Any) -> tuple[Any, Any]:
    input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor([sample["labels"]], dtype=torch.long, device=device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), labels=labels, use_cache=False)
    loss = output.loss
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite loss for {sample['pair_id']}")
    weighted_loss = loss * sample["sample_weight"]
    return loss, weighted_loss


def validation_loss(model: Any, samples: list[dict[str, Any]], torch: Any, device: Any) -> tuple[float, float]:
    model.eval()
    sum_loss = 0.0
    sum_weighted_loss = 0.0
    token_count = 0
    weighted_token_count = 0.0
    with torch.inference_mode():
        for sample in samples:
            loss, weighted_loss = one_loss(model, sample, torch, device)
            sum_loss += float(loss.detach().cpu()) * sample["target_tokens"]
            sum_weighted_loss += float(weighted_loss.detach().cpu()) * sample["target_tokens"]
            token_count += sample["target_tokens"]
            weighted_token_count += sample["sample_weight"] * sample["target_tokens"]
    return sum_loss / token_count, sum_weighted_loss / weighted_token_count


def train(args: argparse.Namespace) -> None:
    train_rows, validation_rows, _, train_samples, validation_samples = checks(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    pilot.selected_gpu_idle(args.device)
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model), torch_dtype=torch.float16, local_files_only=True,
        low_cpu_mem_usage=True, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if args.initial_adapter:
        model = PeftModel.from_pretrained(model, str(args.initial_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        ))
    model.to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.runs_dir / f"{args.experiment_id}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    report = metadata(args, train_rows, validation_rows, train_samples, validation_samples)
    report.update({"epochs_requested": args.epochs, "learning_rate": args.learning_rate,
                   "gradient_accumulation": args.grad_accum, "rank": args.rank,
                   "alpha": args.alpha, "seed": SEED, "device": args.device,
                   "max_sequence_tokens": args.max_sequence_tokens, "history": [], "status": "running"})
    pilot.write_json(run_dir / "run_report.json", report)
    print(f"RUN_DIR={run_dir}", flush=True)
    baseline_loss, baseline_weighted = validation_loss(model, validation_samples, torch, device)
    report["baseline_validation_loss"] = baseline_loss
    report["baseline_weighted_validation_loss"] = baseline_weighted
    print(f"BASELINE_VALIDATION_LOSS={baseline_loss:.6f} WEIGHTED={baseline_weighted:.6f}", flush=True)
    best_weighted = math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = list(range(len(train_samples)))
        random.Random(SEED + epoch).shuffle(order)
        losses = []
        weighted_losses = []
        started = time.time()
        for position, sample_idx in enumerate(order, 1):
            sample = train_samples[sample_idx]
            loss, weighted_loss = one_loss(model, sample, torch, device)
            losses.append(float(loss.detach().cpu()))
            weighted_losses.append(float(weighted_loss.detach().cpu()))
            group_start = ((position - 1) // args.grad_accum) * args.grad_accum
            group_size = min(args.grad_accum, len(order) - group_start)
            group_indices = order[group_start:group_start + group_size]
            group_weight_sum = sum(train_samples[index]["sample_weight"] for index in group_indices)
            scaler.scale(weighted_loss / group_weight_sum).backward()
            if position % args.grad_accum == 0 or position == len(order):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if position % 10 == 0 or position == len(order):
                print(f"TRAIN epoch={epoch}/{args.epochs} sample={position}/{len(order)} loss={losses[-1]:.5f} w_loss={weighted_losses[-1]:.5f}", flush=True)
        val, val_weighted = validation_loss(model, validation_samples, torch, device)
        mean_train = sum(losses) / len(losses)
        train_weight_sum = sum(sample["sample_weight"] for sample in train_samples)
        mean_train_weighted = sum(weighted_losses) / train_weight_sum
        record = {"epoch": epoch, "mean_train_loss": mean_train, "mean_train_weighted": mean_train_weighted, 
                  "validation_loss": val, "validation_weighted": val_weighted,
                  "epoch_seconds": time.time() - started}
        report["history"].append(record)
        if val_weighted < best_weighted:
            best_weighted = val_weighted
            model.save_pretrained(run_dir / "best_adapter", safe_serialization=True)
            report["best_epoch"] = epoch
            report["best_validation_loss"] = val
            report["best_weighted_validation_loss"] = val_weighted
        pilot.write_json(run_dir / "run_report.json", report)
        print(f"EPOCH_DONE epoch={epoch} train_loss={mean_train:.6f} train_weighted={mean_train_weighted:.6f} validation_loss={val:.6f} val_weighted={val_weighted:.6f} best_weighted={best_weighted:.6f}", flush=True)
    report["status"] = "completed"
    report["peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated(device) / 1024**2
    pilot.write_json(run_dir / "run_report.json", report)
    print(f"TRIAL_OK run_report={run_dir / 'run_report.json'}", flush=True)


def evaluate(args: argparse.Namespace) -> None:
    _, rows, tokenizer, _, _ = checks(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    pilot.selected_gpu_idle(args.device)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    model = pilot.model_load(args.model, args.adapter, torch)
    model.to(device)
    model.generation_config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    predictions = []
    for index, row in enumerate(rows, 1):
        prompt = tokenizer.apply_chat_template(pilot.messages(row)[:2], tokenize=True, add_generation_prompt=True)
        input_ids = torch.tensor([list(prompt)], dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            generated = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                       max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
        raw = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
        parsed = pilot.extract_json(raw)
        valid = pilot.validate_prediction(parsed)
        predictions.append({"pair_id": row["pair_id"], "jd_id": row["jd_id"], "raw_output": raw,
                            "prediction": parsed, "json_parseable": parsed is not None,
                            "schema_valid": valid, "gold": row["target"]["ai_evaluation"]})
        print(f"EVAL sample={index}/{len(rows)} json={parsed is not None} schema={valid}", flush=True)
    valid_rows = [p for p in predictions if p["schema_valid"]]
    summary = {"count": len(rows), "json_parse_rate": sum(p["json_parseable"] for p in predictions) / len(rows),
               "schema_valid_rate": len(valid_rows) / len(rows),
               "score_mae_valid_only": (sum(abs(p["prediction"]["overall_score"] - p["gold"]["overall_score"])
                                            for p in valid_rows) / len(valid_rows)) if valid_rows else None,
               "valid_count": len(valid_rows), "adapter": str(args.adapter) if args.adapter else None,
               "caveat": "Teacher-label comparison on held-out JD pairs, not independent human ground truth"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    pilot.write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--expected-train-count", type=int, default=2012)
    parser.add_argument("--expected-validation-count", type=int, default=488)
    parser.add_argument("--experiment-id", default="qwen_matching_v3_2500_continue_epoch2_v1")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--max-sequence-tokens", type=int, default=8192)
    parser.add_argument("--report", type=Path, default=DATA / "continuation_preflight_report.json")
    parser.add_argument("--runs-dir", type=Path, default=TASK / "runs")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--initial-adapter", type=Path, default=INITIAL_ADAPTER)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, default=DATA / "predictions.jsonl")
    parser.add_argument("--summary", type=Path, default=DATA / "evaluation_summary.json")
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
