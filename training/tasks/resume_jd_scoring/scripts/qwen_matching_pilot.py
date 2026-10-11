#!/usr/bin/env python3
"""Small-data all-train LoRA feasibility run for Qwen resume matching.

This diagnostic intentionally trains on every supplied canonical annotation.
It is not a validation or generalization benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TASK = Path("/root/resume/training/tasks/resume_jd_scoring")
DEFAULT_DATA = TASK / "prepared_data/qwen_matching_pilot40_v2/annotations.jsonl"
DEFAULT_MODEL = Path("/root/resume/models/qwen-7b-chat")
DIMENSIONS = (
    "technical", "experience", "education", "communication", "leadership", "stability"
)
SYSTEM_PROMPT = """You are a resume-to-job matching evaluator. Compare the English job description with only facts present in the structured resume JSON. Ignore name, contact details, and protected personal attributes. Do not infer qualifications that are not evidenced. Return exactly one JSON object with these fields: overall_score (integer 0-100), radar_dimensions (integers technical, experience, education, communication, leadership, stability, each 0-100), pros (up to 3 concise English evidence-based strings), cons (up to 3 concise English gaps), and advice (one concise English paragraph). Assess fit for this specific job, not general resume quality. Use 50 for a radar dimension with no relevant job requirement or evidence. Do not include Markdown, explanations outside the JSON, or hidden reasoning."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 40:
        raise RuntimeError(f"pilot must contain exactly 40 rows; got {len(rows)}")
    pair_ids = [str(row.get("pair_id") or "") for row in rows]
    if any(not value for value in pair_ids) or len(set(pair_ids)) != 40:
        raise RuntimeError("pair_id must be present and unique for all 40 rows")
    counts = Counter(str(row.get("jd_id") or "") for row in rows)
    if len(counts) != 5 or set(counts.values()) != {8}:
        raise RuntimeError(f"expected 5 JDs with 8 rows each; got {dict(counts)}")
    for row in rows:
        if row.get("input_mode") != "structured_json":
            raise RuntimeError(f"unexpected input_mode: {row.get('pair_id')}")
        source = row.get("input") or {}
        target = (row.get("target") or {}).get("ai_evaluation") or {}
        if not isinstance(source.get("jd_text"), str) or not isinstance(source.get("resume_json"), dict):
            raise RuntimeError(f"invalid model input: {row.get('pair_id')}")
        if not isinstance(target.get("overall_score"), int) or not 0 <= target["overall_score"] <= 100:
            raise RuntimeError(f"invalid target overall_score: {row.get('pair_id')}")
        radar = target.get("radar_dimensions") or {}
        if set(radar) != set(DIMENSIONS) or any(not isinstance(v, int) or not 0 <= v <= 100 for v in radar.values()):
            raise RuntimeError(f"invalid target radar_dimensions: {row.get('pair_id')}")
        if not isinstance(target.get("pros"), list) or not isinstance(target.get("cons"), list) or not isinstance(target.get("advice"), str):
            raise RuntimeError(f"invalid target explanations: {row.get('pair_id')}")
    return rows


def user_content(row: dict[str, Any]) -> str:
    return "Job description:\n" + row["input"]["jd_text"] + "\n\nStructured resume JSON:\n" + json.dumps(
        row["input"]["resume_json"], ensure_ascii=False, separators=(",", ":")
    )


def target_content(row: dict[str, Any]) -> str:
    return json.dumps(row["target"]["ai_evaluation"], ensure_ascii=False, separators=(",", ":"))


def messages(row: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content(row)},
        {"role": "assistant", "content": target_content(row)},
    ]


def tokenize_rows(rows: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        prompt_messages = messages(row)[:2]
        prompt_ids = tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, add_generation_prompt=True
        )
        full_ids = tokenizer.apply_chat_template(messages(row), tokenize=True, add_generation_prompt=False)
        prompt_ids = list(prompt_ids)
        full_ids = list(full_ids)
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise RuntimeError(f"chat-template prefix mismatch for {row['pair_id']}")
        if len(full_ids) == len(prompt_ids):
            raise RuntimeError(f"empty target token sequence for {row['pair_id']}")
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        result.append({
            "pair_id": row["pair_id"], "jd_id": row["jd_id"], "input_ids": full_ids,
            "labels": labels, "prompt_tokens": len(prompt_ids),
            "target_tokens": len(full_ids) - len(prompt_ids), "sequence_tokens": len(full_ids),
        })
    return result


def load_tokenizer(model_path: Path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, use_fast=True)
    if not tokenizer.chat_template:
        raise RuntimeError("Qwen tokenizer has no chat_template")
    return tokenizer


def prepare(args: argparse.Namespace) -> int:
    data_path = args.data.resolve()
    rows = load_rows(data_path)
    tokenizer = load_tokenizer(args.model.resolve())
    encoded = tokenize_rows(rows, tokenizer)
    maximum = max(row["sequence_tokens"] for row in encoded)
    if maximum > args.max_sequence_tokens:
        over = [row["pair_id"] for row in encoded if row["sequence_tokens"] > args.max_sequence_tokens]
        raise RuntimeError(
            f"max sequence is {maximum}, above configured {args.max_sequence_tokens}; "
            f"do not silently truncate. Oversize rows: {over}"
        )
    report = {
        "experiment_id": "qwen_matching_pilot40_v2_all_train",
        "data_path": str(data_path), "data_sha256": sha256_file(data_path),
        "base_model": str(args.model.resolve()), "sample_count": len(rows),
        "training_rows": 40, "validation_rows": 0, "test_rows": 0,
        "all_rows_used_for_training": True,
        "review_status_counts": dict(Counter((row.get("audit") or {}).get("review_status", "missing") for row in rows)),
        "jd_counts": dict(Counter(row["jd_id"] for row in rows)),
        "sequence_tokens": {
            "min": min(row["sequence_tokens"] for row in encoded),
            "median": sorted(row["sequence_tokens"] for row in encoded)[len(encoded)//2],
            "max": maximum,
            "target_max": max(row["target_tokens"] for row in encoded),
            "samples": [{k: row[k] for k in ("pair_id", "sequence_tokens", "prompt_tokens", "target_tokens")} for row in encoded],
        },
        "max_sequence_tokens": args.max_sequence_tokens,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "tokenizer_chat_template": "qwen2_tokenizer.apply_chat_template",
    }
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "sequence_tokens"}, ensure_ascii=False, indent=2))
    print(json.dumps({"sequence_tokens": {k: v for k, v in report["sequence_tokens"].items() if k != "samples"}}, indent=2))
    print("QWEN_MATCHING_PREPARE_OK")
    return 0


def selected_gpu_idle(device: int) -> None:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    entries = {}
    for line in result.stdout.splitlines():
        index, used = line.split(",", 1)
        entries[int(index.strip())] = int(used.strip())
    if device not in entries:
        raise RuntimeError(f"GPU {device} not found")
    if entries[device] > 1500:
        raise RuntimeError(f"GPU {device} currently uses {entries[device]} MiB; refusing to interfere")


def model_load(model_path: Path, adapter: Path | None, torch: Any):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), torch_dtype=torch.float16, local_files_only=True,
        low_cpu_mem_usage=True, attn_implementation="sdpa",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    model.config.use_cache = True
    return model


def train(args: argparse.Namespace) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    data_path = args.data.resolve()
    rows = load_rows(data_path)
    tokenizer = load_tokenizer(args.model.resolve())
    encoded = tokenize_rows(rows, tokenizer)
    longest = max(row["sequence_tokens"] for row in encoded)
    if longest > args.max_sequence_tokens:
        raise RuntimeError(f"row length {longest} exceeds {args.max_sequence_tokens}; refusing truncation")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    selected_gpu_idle(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    seed = 20260924
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model.resolve()), torch_dtype=torch.float16, local_files_only=True,
        low_cpu_mem_usage=True, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.train()
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("no trainable LoRA parameters")
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.runs_dir / f"qwen_matching_pilot40_v2_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    config = {
        "experiment_id": "qwen_matching_pilot40_v2_all_train", "base_model": str(args.model.resolve()),
        "data_path": str(data_path), "data_sha256": sha256_file(data_path),
        "sample_count": 40, "train_count": 40, "validation_count": 0, "test_count": 0,
        "all_rows_used_for_training": True, "epochs": args.epochs, "batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum, "learning_rate": args.learning_rate,
        "max_sequence_tokens": args.max_sequence_tokens, "lora_rank": args.rank,
        "lora_alpha": args.alpha, "target_modules": ["q_proj", "v_proj"],
        "precision": "fp16", "attention": "sdpa", "seed": seed,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "pair_ids": [row["pair_id"] for row in rows],
    }
    write_json(run_dir / "run_config.json", config)
    history = []
    step = 0
    optimizer.zero_grad(set_to_none=True)
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(rows)))
        random.Random(seed + epoch).shuffle(order)
        losses = []
        for position, row_idx in enumerate(order, 1):
            sample = encoded[row_idx]
            input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([sample["labels"]], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
                loss = output.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} pair={sample['pair_id']}")
            losses.append(float(loss.detach().cpu()))
            scaler.scale(loss / args.grad_accum).backward()
            if position % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
            if position % 10 == 0 or position == len(rows):
                print(f"epoch={epoch}/{args.epochs} sample={position}/40 step={step} pair={sample['pair_id']} loss={losses[-1]:.6f}", flush=True)
        mean_loss = sum(losses) / len(losses)
        entry = {"epoch": epoch, "mean_train_loss": mean_loss, "steps": step, "seconds": time.time()-started}
        history.append(entry)
        print(f"EPOCH_DONE epoch={epoch} mean_train_loss={mean_loss:.6f}", flush=True)
        if epoch in {1, max(1, args.epochs // 2), args.epochs}:
            checkpoint = run_dir / "checkpoints" / f"epoch_{epoch:02d}"
            model.save_pretrained(checkpoint, safe_serialization=True)
            write_json(checkpoint / "checkpoint.json", {"epoch": epoch, "mean_train_loss": mean_loss, "data_sha256": config["data_sha256"]})
            print(f"CHECKPOINT_SAVED epoch={epoch} path={checkpoint}", flush=True)
    model.config.use_cache = True
    final_dir = run_dir / "adapter"
    model.save_pretrained(final_dir, safe_serialization=True)
    try:
        with torch.no_grad():
            peak = torch.cuda.max_memory_allocated(device) / 1024**2
    except Exception:
        peak = None
    report = {
        **config, "run_dir": str(run_dir), "final_adapter": str(final_dir),
        "training_history": history, "optimizer_steps": step,
        "peak_gpu_memory_mb": peak, "elapsed_seconds": time.time()-started,
        "status": "completed", "interpretation": "all 40 rows were used for training; train-fit diagnostic only",
        "adapter_sha256": {p.name: sha256_file(p) for p in final_dir.iterdir() if p.is_file()},
    }
    write_json(run_dir / "training_report.json", report)
    print(f"TRAINING_REPORT={run_dir / 'training_report.json'}", flush=True)
    print("QWEN_MATCHING_TRAINING_OK", flush=True)
    return 0


def extract_json(text: str) -> dict[str, Any] | None:
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.IGNORECASE)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[start:index+1])
                    return value if isinstance(value, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def validate_prediction(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {"overall_score", "radar_dimensions", "pros", "cons", "advice"}:
        return False
    score = value.get("overall_score")
    radar = value.get("radar_dimensions")
    if not isinstance(score, int) or not 0 <= score <= 100:
        return False
    if not isinstance(radar, dict) or set(radar) != set(DIMENSIONS):
        return False
    if any(not isinstance(radar.get(key), int) or not 0 <= radar[key] <= 100 for key in DIMENSIONS):
        return False
    if not isinstance(value.get("pros"), list) or len(value["pros"]) > 3 or any(not isinstance(x, str) for x in value["pros"]):
        return False
    if not isinstance(value.get("cons"), list) or len(value["cons"]) > 3 or any(not isinstance(x, str) for x in value["cons"]):
        return False
    return isinstance(value.get("advice"), str)


def evaluate(args: argparse.Namespace) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    data_path = args.data.resolve()
    rows = load_rows(data_path)
    tokenizer = load_tokenizer(args.model.resolve())
    import torch
    selected_gpu_idle(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda:0")
    model = model_load(args.model.resolve(), args.adapter.resolve() if args.adapter else None, torch)
    model.to(device)
    model.generation_config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    predictions = []
    started = time.time()
    for idx, row in enumerate(rows, 1):
        prompt_ids = tokenizer.apply_chat_template(messages(row)[:2], tokenize=True, add_generation_prompt=True)
        input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        started_one = time.time()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            generated = model.generate(
                input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=args.max_new_tokens,
                do_sample=False, num_beams=1, use_cache=True,
            )
        raw = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
        pred = extract_json(raw)
        gold = row["target"]["ai_evaluation"]
        item = {
            "pair_id": row["pair_id"], "jd_id": row["jd_id"],
            "raw_output": raw, "prediction": pred,
            "json_parseable": pred is not None,
            "schema_valid": validate_prediction(pred),
            "gold": gold,
            "latency_seconds": time.time()-started_one,
        }
        predictions.append(item)
        print(f"sample={idx}/40 pair={row['pair_id']} json={item['json_parseable']} schema={item['schema_valid']} seconds={item['latency_seconds']:.2f}", flush=True)
    parseable = [p for p in predictions if p["schema_valid"]]
    n = len(rows)
    summary = {
        "run_name": args.run_name,
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "sample_count": n, "all_rows_used_for_training_in_this_experiment": True,
        "json_parse_rate": sum(p["json_parseable"] for p in predictions) / n,
        "schema_valid_rate": len(parseable) / n,
        "overall_score_mae_on_training_rows": (sum(abs(p["prediction"]["overall_score"]-p["gold"]["overall_score"]) for p in parseable) / len(parseable)) if parseable else None,
        "radar_mae_on_training_rows": {
            key: (sum(abs(p["prediction"]["radar_dimensions"][key]-p["gold"]["radar_dimensions"][key]) for p in parseable) / len(parseable)) if parseable else None
            for key in DIMENSIONS
        },
        "average_radar_mae_on_training_rows": (sum(abs(p["prediction"]["radar_dimensions"][key]-p["gold"]["radar_dimensions"][key]) for p in parseable for key in DIMENSIONS) / (len(parseable)*len(DIMENSIONS))) if parseable else None,
        "prediction_sample_count": len(parseable),
        "mean_latency_seconds": sum(p["latency_seconds"] for p in predictions) / n,
        "elapsed_seconds": time.time()-started,
        "interpretation": "train-fit feasibility diagnostic only; no validation/test/generalization claim",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False, separators=(",", ":")) + "\n")
    write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"PREDICTIONS={args.output}", flush=True)
    print(f"SUMMARY={args.summary}", flush=True)
    print("QWEN_MATCHING_EVALUATION_OK", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=DEFAULT_DATA)
    prep.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    prep.add_argument("--output", type=Path, default=TASK / "runs/qwen_matching_pilot40_v2/prepare_report.json")
    prep.add_argument("--max-sequence-tokens", type=int, default=8192)
    prep.set_defaults(func=prepare)
    fit = sub.add_parser("train")
    fit.add_argument("--data", type=Path, default=DEFAULT_DATA)
    fit.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    fit.add_argument("--device", type=int, default=1)
    fit.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--grad-accum", type=int, default=4)
    fit.add_argument("--learning-rate", type=float, default=1e-4)
    fit.add_argument("--max-sequence-tokens", type=int, default=8192)
    fit.add_argument("--rank", type=int, default=8)
    fit.add_argument("--alpha", type=int, default=16)
    fit.add_argument("--runs-dir", type=Path, default=TASK / "runs")
    fit.set_defaults(func=train)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ev.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ev.add_argument("--adapter", type=Path)
    ev.add_argument("--device", type=int, default=1)
    ev.add_argument("--max-new-tokens", type=int, default=512)
    ev.add_argument("--run-name", required=True)
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--summary", type=Path, required=True)
    ev.set_defaults(func=evaluate)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
