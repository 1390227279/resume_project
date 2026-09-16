#!/usr/bin/env python3
"""Create deterministic BM25 or English-BGE scores for the fixed benchmark.

This runner intentionally does not read matching labels. It produces model
scores only; ranking metrics are computed by evaluate_ranking.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModel, AutoTokenizer


TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?")
DEFAULT_CONFIG = Path(
    "/root/resume/training/tasks/resume_jd_scoring/configs/"
    "matching_benchmark_v1.yaml"
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text or "")]


def load_target(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict) and isinstance(value.get("target"), dict):
        value = value["target"]
    if not isinstance(value, dict):
        raise ValueError(f"GT JSON root is not an object: {path}")
    return value


def load_source_texts(
    root: Path,
    resume_ids: set[str],
    source: str,
    external_path: Path | None,
) -> dict[str, str]:
    values: dict[str, str] = {}
    if source == "external_jsonl":
        if external_path is None:
            raise ValueError("--external-jsonl is required for external_jsonl")
        with external_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                resume_id = str(row.get("resume_id", "")).strip()
                if not resume_id:
                    raise ValueError(f"external row {line_no} has no resume_id")
                if "raw_text" in row:
                    text = str(row["raw_text"])
                elif "text" in row:
                    text = str(row["text"])
                elif "parsed_resume" in row:
                    text = json.dumps(
                        row["parsed_resume"],
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                else:
                    raise ValueError(
                        f"external row {line_no} needs raw_text, text, or parsed_resume"
                    )
                values[resume_id] = text
        return {key: values[key] for key in resume_ids if key in values}

    for resume_id in resume_ids:
        if source == "gt_raw_text":
            path = root / "resumes/raw_text" / f"{resume_id}.txt"
            values[resume_id] = path.read_text(encoding="utf-8")
        elif source == "gt_json":
            path = root / "resumes/gt_json" / f"{resume_id}.json"
            values[resume_id] = json.dumps(
                load_target(path),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        else:
            raise ValueError(f"unsupported source: {source}")
    return values


def bm25_scores(
    query: str,
    documents: list[str],
    k1: float,
    b: float,
) -> list[float]:
    tokenized_docs = [tokenize(value) for value in documents]
    query_tokens = tokenize(query)
    document_frequency: defaultdict[str, int] = defaultdict(int)
    for tokens in tokenized_docs:
        for token in set(tokens):
            document_frequency[token] += 1
    average_length = (
        sum(len(tokens) for tokens in tokenized_docs) / len(tokenized_docs)
        if tokenized_docs
        else 0.0
    )
    document_count = len(tokenized_docs)
    scores: list[float] = []
    for tokens in tokenized_docs:
        counts = defaultdict(int)
        for token in tokens:
            counts[token] += 1
        length = len(tokens)
        score = 0.0
        for token in query_tokens:
            df = document_frequency.get(token, 0)
            if not df:
                continue
            idf = math.log(
                1.0 + (document_count - df + 0.5) / (df + 0.5)
            )
            frequency = counts[token]
            denominator = frequency + k1 * (
                1.0 - b + b * length / max(average_length, 1.0)
            )
            score += idf * frequency * (k1 + 1.0) / max(denominator, 1e-12)
        scores.append(score)
    return scores


class BGEEncoder:
    def __init__(self, model_path: str, device: str, max_length: int, batch_size: int):
        self.device = torch.device(device)
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.model = AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
        ).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start : start + self.batch_size]
            batch = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.extend(pooled.cpu().tolist())
        return vectors


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--method", choices=("bm25", "bge_en"), required=True)
    parser.add_argument(
        "--source",
        choices=("gt_raw_text", "gt_json", "external_jsonl"),
        default="gt_raw_text",
    )
    parser.add_argument("--external-jsonl", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-id", default="matching_benchmark_v1")
    parser.add_argument("--condition", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--model-path", default="")
    args = parser.parse_args()

    config = load_config(args.config)
    root = Path(config["benchmark_root"]).resolve()
    pair_rows = read_csv(root / "manifests/pair_manifest.csv")
    jd_rows = read_csv(root / "manifests/jd_manifest.csv")
    jd_texts = {
        row["jd_id"]: (root / row["source_file"]).read_text(encoding="utf-8")
        for row in jd_rows
    }
    pairs_by_jd: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in pair_rows:
        pairs_by_jd[row["jd_id"]].append(row)
    resume_ids = {row["resume_id"] for row in pair_rows}
    source_texts = load_source_texts(
        root,
        resume_ids,
        args.source,
        args.external_jsonl,
    )
    missing = sorted(resume_ids - set(source_texts))
    if missing:
        raise RuntimeError(f"missing source text for resumes: {missing}")

    condition = args.condition or f"{args.method}_{args.source}"
    scores: dict[tuple[str, str], float] = {}
    model_path = args.model_path or str(config["bge_en_model"])
    device = args.device or str(config.get("device", "cpu"))
    max_length = int(config.get("max_length", 512))
    batch_size = int(config.get("batch_size", 8))

    if args.method == "bm25":
        bm25_config = config.get("bm25", {})
        k1 = float(bm25_config.get("k1", 1.5))
        b = float(bm25_config.get("b", 0.75))
        for jd_id, rows in sorted(pairs_by_jd.items()):
            documents = [source_texts[row["resume_id"]] for row in rows]
            values = bm25_scores(jd_texts[jd_id], documents, k1, b)
            for row, score in zip(rows, values):
                scores[(jd_id, row["resume_id"])] = float(score)
    else:
        encoder = BGEEncoder(model_path, device, max_length, batch_size)
        all_texts = ["Represent this sentence for searching relevant passages: " + jd_texts[jd_id] for jd_id in sorted(jd_texts)]
        all_texts += [source_texts[resume_id] for resume_id in sorted(resume_ids)]
        vectors = encoder.encode(all_texts)
        jd_vectors = {
            jd_id: vectors[index]
            for index, jd_id in enumerate(sorted(jd_texts))
        }
        offset = len(jd_vectors)
        resume_vectors = {
            resume_id: vectors[offset + index]
            for index, resume_id in enumerate(sorted(resume_ids))
        }
        for row in pair_rows:
            jd_vector = jd_vectors[row["jd_id"]]
            resume_vector = resume_vectors[row["resume_id"]]
            scores[(row["jd_id"], row["resume_id"])] = float(
                sum(a * b for a, b in zip(jd_vector, resume_vector))
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "experiment_id",
                "condition",
                "jd_id",
                "resume_id",
                "model_score",
                "status",
            ),
        )
        writer.writeheader()
        for row in pair_rows:
            key = (row["jd_id"], row["resume_id"])
            writer.writerow(
                {
                    "experiment_id": args.experiment_id,
                    "condition": condition,
                    "jd_id": row["jd_id"],
                    "resume_id": row["resume_id"],
                    "model_score": f"{scores[key]:.10f}",
                    "status": "ok",
                }
            )

    metadata = {
        "experiment_id": args.experiment_id,
        "condition": condition,
        "method": args.method,
        "source": args.source,
        "benchmark_root": str(root),
        "pair_manifest_sha256": file_sha256(root / "manifests/pair_manifest.csv"),
        "model_path": model_path if args.method == "bge_en" else None,
        "device": device if args.method == "bge_en" else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(pair_rows),
    }
    args.output.with_suffix(args.output.suffix + ".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"predictions={args.output}")
    print("TEXT_BASELINE_SCORING_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

