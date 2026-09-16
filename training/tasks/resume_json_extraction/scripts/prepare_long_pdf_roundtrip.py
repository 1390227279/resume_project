#!/usr/bin/env python3
"""Create a reproducible multi-page PDF fixture from one validation long image."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import fitz
from PIL import Image


TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = Path("/root/resume/data/private/resume_jd_match_dataset")
DEFAULT_PREPARED = TASK_ROOT / "prepared_data" / "validation.jsonl"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sample(path: Path, sample_id: str) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("sample_id") == sample_id:
                if row.get("split") != "validation":
                    raise RuntimeError("roundtrip fixture must come from validation split")
                return row
    raise RuntimeError(f"sample not found in validation data: {sample_id}")


def row_ink_counts(image: Image.Image) -> list[int]:
    grayscale = image.convert("L")
    counts = []
    for y in range(grayscale.height):
        row = grayscale.crop((0, y, grayscale.width, y + 1))
        counts.append(sum(1 for pixel in row.get_flattened_data() if pixel < 235))
    return counts


def find_page_cuts(image: Image.Image, page_count: int, search_radius: int = 260) -> list[int]:
    if page_count < 2:
        raise RuntimeError("page_count must be at least 2")
    if image.height < page_count * 300:
        raise RuntimeError("image is too short for requested page count")
    ink = row_ink_counts(image)
    cuts = [0]
    for index in range(1, page_count):
        ideal = round(image.height * index / page_count)
        lower = max(cuts[-1] + 250, ideal - search_radius)
        upper = min(image.height - (page_count - index) * 250, ideal + search_radius)
        if lower >= upper:
            raise RuntimeError("could not find a safe page boundary")
        cut = min(range(lower, upper + 1), key=lambda y: (ink[y], abs(y - ideal)))
        cuts.append(cut)
    cuts.append(image.height)
    return cuts


def write_pdf(source: Image.Image, cuts: list[int], pdf_path: Path, scratch: Path) -> None:
    document = fitz.open()
    try:
        for page_number, (top, bottom) in enumerate(zip(cuts, cuts[1:]), start=1):
            crop_path = scratch / f"source_page_{page_number:02d}.png"
            crop = source.crop((0, top, source.width, bottom))
            crop.save(crop_path, format="PNG", optimize=True)
            page = document.new_page(width=crop.width, height=crop.height)
            page.insert_image(page.rect, filename=str(crop_path), keep_proportion=False)
        document.save(pdf_path, deflate=True)
    finally:
        document.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-id", default="OCRJSON_deepseek_resume_0014")
    parser.add_argument("--pages", type=int, default=3)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(output_dir, 0o700)
    scratch = output_dir / "source_pages"
    scratch.mkdir(mode=0o700)

    sample = load_sample(args.prepared.expanduser().resolve(), args.sample_id)
    image_path = args.dataset_root.expanduser().resolve() / sample["image"]
    if not image_path.is_file():
        raise RuntimeError(f"source image missing: {image_path}")

    with Image.open(image_path) as source:
        source = source.convert("RGB")
        cuts = find_page_cuts(source, args.pages)
        pdf_path = output_dir / "english_resume_roundtrip.pdf"
        write_pdf(source, cuts, pdf_path, scratch)
        source_size = list(source.size)

    manifest = {
        "version": "english_long_pdf_roundtrip_v1",
        "sample_id": sample["sample_id"],
        "resume_id": sample["resume_id"],
        "split": "validation",
        "source_image": str(image_path),
        "source_image_sha256": sha256(image_path),
        "source_image_size": source_size,
        "pdf_path": str(pdf_path),
        "pdf_sha256": sha256(pdf_path),
        "page_count": args.pages,
        "cuts": cuts,
        "gold": sample["target"],
    }
    manifest_path = output_dir / "fixture_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.chmod(manifest_path, 0o600)
    os.chmod(pdf_path, 0o600)
    print(json.dumps({k: v for k, v in manifest.items() if k != "gold"}, indent=2))
    print(f"fixture_manifest={manifest_path}")
    print("LONG_PDF_FIXTURE_OK")


if __name__ == "__main__":
    main()
