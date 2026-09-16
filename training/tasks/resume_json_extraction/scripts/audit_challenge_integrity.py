#!/usr/bin/env python3
"""Read-only integrity and leakage audit for the fixed challenge set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from metrics_v2 import schema_valid_v2  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def body_text(target: Any) -> str:
    copied = json.loads(canonical(target))
    basics = copied.get("basics") if isinstance(copied, dict) else None
    if isinstance(basics, dict):
        for field in ("name", "email", "phone"):
            basics.pop(field, None)
    return re.sub(r"\s+", " ", canonical(copied).casefold()).strip()


def duplicate_groups(records: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        value = row.get(key)
        if value:
            groups[str(value)].append(row)
    return [
        {"fingerprint": value, "samples": [row["sample_id"] for row in rows]}
        for value, rows in groups.items()
        if len(rows) > 1
    ]


def cross_near_pairs(
    challenge: list[dict[str, Any]], reference: list[dict[str, Any]], limit: int = 100
) -> list[dict[str, Any]]:
    matches = []
    for left in challenge:
        left_text = left["body_text"]
        for right in reference:
            right_text = right["body_text"]
            ratio = min(len(left_text), len(right_text)) / max(len(left_text), len(right_text))
            if ratio < 0.88:
                continue
            coarse = SequenceMatcher(None, left_text[::8], right_text[::8], autojunk=False)
            if coarse.quick_ratio() < 0.90:
                continue
            score = SequenceMatcher(None, left_text, right_text, autojunk=False).ratio()
            if score >= 0.90:
                matches.append(
                    {
                        "score": round(score, 6),
                        "challenge_sample": left["sample_id"],
                        "reference_sample": right["sample_id"],
                    }
                )
    return sorted(matches, key=lambda item: item["score"], reverse=True)[:limit]


def write_json(path: Path, value: Any, force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"output exists; pass --force: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp, 0o600)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenge-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    challenge_root = args.challenge_root.resolve()
    reference_root = args.reference_root.resolve()
    challenge_path = challenge_root / "data/annotations/challenge.jsonl"
    challenge = read_jsonl(challenge_path)
    reference = []
    for split in ("train", "validation", "test"):
        for row in read_jsonl(reference_root / f"data/splits/{split}.jsonl"):
            row = dict(row)
            row["source_split"] = split
            reference.append(row)

    errors = []
    for row in challenge:
        row["target_sha256"] = sha256_bytes(canonical(row.get("target")).encode("utf-8"))
        row["body_text"] = body_text(row.get("target"))
        row["body_sha256"] = sha256_bytes(row["body_text"].encode("utf-8"))
        image_path = challenge_root / str(row.get("image") or "")
        row["image_sha256_actual"] = sha256_file(image_path)
        metadata = row.get("metadata") or {}
        if row.get("split") != "challenge":
            errors.append(f"split:{row.get('sample_id')}:{row.get('split')}")
        if not schema_valid_v2(row.get("target")):
            errors.append(f"schema:{row.get('sample_id')}")
        if row["image_sha256_actual"] is None:
            errors.append(f"missing_image:{row.get('sample_id')}")
        if metadata.get("image_sha256") != row["image_sha256_actual"]:
            errors.append(f"image_hash:{row.get('sample_id')}")
        if metadata.get("usage") != "challenge_only" or metadata.get("allow_training") is not False:
            errors.append(f"usage_contract:{row.get('sample_id')}")

    for row in reference:
        row["target_sha256"] = sha256_bytes(canonical(row.get("target")).encode("utf-8"))
        row["body_text"] = body_text(row.get("target"))
        row["body_sha256"] = sha256_bytes(row["body_text"].encode("utf-8"))
        row["image_sha256_actual"] = sha256_file(reference_root / str(row.get("image") or ""))

    reference_hashes = {
        key: {row[key] for row in reference if row.get(key)}
        for key in ("target_sha256", "body_sha256", "image_sha256_actual")
    }
    cross_exact = {
        key: [row["sample_id"] for row in challenge if row.get(key) in reference_hashes[key]]
        for key in reference_hashes
    }
    sample_ids = [str(row.get("sample_id")) for row in challenge]
    resume_ids = [str(row.get("resume_id")) for row in challenge]
    report = {
        "version": 1,
        "created_at": utc_now(),
        "read_only": True,
        "challenge_root": str(challenge_root),
        "reference_root": str(reference_root),
        "record_count": len(challenge),
        "unique_sample_ids": len(set(sample_ids)),
        "unique_resume_ids": len(set(resume_ids)),
        "category_counts": dict(Counter((row.get("metadata") or {}).get("category") for row in challenge)),
        "layout_counts": dict(Counter((row.get("metadata") or {}).get("layout_type") for row in challenge)),
        "degradation_counts": dict(Counter(((row.get("metadata") or {}).get("degradation") or {}).get("type") for row in challenge)),
        "page_count_distribution": dict(Counter(str((row.get("metadata") or {}).get("page_count")) for row in challenge)),
        "internal_duplicate_sample_ids": duplicate_groups(challenge, "sample_id"),
        "internal_duplicate_resume_ids": duplicate_groups(challenge, "resume_id"),
        "internal_duplicate_targets": duplicate_groups(challenge, "target_sha256"),
        "internal_duplicate_bodies": duplicate_groups(challenge, "body_sha256"),
        "internal_duplicate_images": duplicate_groups(challenge, "image_sha256_actual"),
        "cross_v2_exact_duplicates": cross_exact,
        "cross_v2_near_body_pairs": cross_near_pairs(challenge, reference),
        "errors": errors,
    }
    report["pass"] = (
        len(challenge) == 100
        and len(set(sample_ids)) == 100
        and len(set(resume_ids)) == 100
        and not errors
        and not any(report[key] for key in (
            "internal_duplicate_sample_ids", "internal_duplicate_resume_ids",
            "internal_duplicate_targets", "internal_duplicate_bodies", "internal_duplicate_images",
        ))
        and not any(cross_exact.values())
        and not report["cross_v2_near_body_pairs"]
    )
    write_json(args.output.resolve(), report, args.force)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"output={args.output.resolve()}")
    print("CHALLENGE_INTEGRITY_OK" if report["pass"] else "CHALLENGE_INTEGRITY_WARN")
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
