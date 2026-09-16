#!/usr/bin/env python3
"""Run the frozen extraction candidate on one complete resume image.

For a PDF, all rendered pages are vertically stitched into one long image by
default, then sent to the model in one inference call. The legacy page-by-page
mode remains available only as an explicit diagnostic option.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import fitz
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
TASK_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_baseline import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_PROMPT_CONFIG,
    install_generation_guard,
    load_config,
    load_prompt_profile,
    sha256_file,
    utc_now,
    write_json,
)
from metrics import normalize_parsed_resume, parse_prediction, repetition_stats  # noqa: E402


DEFAULT_ADAPTER = (
    TASK_ROOT
    / "outputs"
    / "extraction2659_long_v1_20260816_015433"
    / "checkpoint-epoch-2"
)
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def validate_input(path: Path) -> str:
    if not path.is_file():
        raise RuntimeError(f"输入文件不存在：{path}")
    suffix = path.suffix.casefold()
    if suffix == ".pdf":
        return "pdf"
    if suffix in SUPPORTED_IMAGE_SUFFIXES:
        return "image"
    raise RuntimeError("仅支持 PDF、PNG、JPG、JPEG 或 WEBP")


def render_pdf_pages(pdf_path: Path, output_dir: Path, dpi: int) -> list[Path]:
    document = fitz.open(pdf_path)
    try:
        if document.needs_pass:
            raise RuntimeError("PDF 已加密，无法读取")
        if document.page_count <= 0:
            raise RuntimeError("PDF 没有页面")
        scale = dpi / 72.0
        matrix = fitz.Matrix(scale, scale)
        pages: list[Path] = []
        for index in range(document.page_count):
            page_path = output_dir / f"page_{index + 1:04d}.png"
            pixmap = document.load_page(index).get_pixmap(
                matrix=matrix,
                colorspace=fitz.csRGB,
                alpha=False,
            )
            pixmap.save(page_path)
            pages.append(page_path)
        return pages
    finally:
        document.close()


def stitch_pages_vertically(
    page_paths: list[Path], output_path: Path, gap: int = 0
) -> dict[str, Any]:
    if not page_paths:
        raise RuntimeError("没有可拼接的 PDF 页面")
    if gap < 0 or gap > 512:
        raise RuntimeError("页面间距必须在0到512像素之间")

    opened = [Image.open(path).convert("RGB") for path in page_paths]
    try:
        width = max(image.width for image in opened)
        height = sum(image.height for image in opened) + gap * (len(opened) - 1)
        stitched = Image.new("RGB", (width, height), "white")
        y = 0
        placements = []
        for page_number, image in enumerate(opened, start=1):
            x = (width - image.width) // 2
            stitched.paste(image, (x, y))
            placements.append(
                {
                    "page_number": page_number,
                    "x": x,
                    "y": y,
                    "width": image.width,
                    "height": image.height,
                }
            )
            y += image.height + gap
        output_path.parent.mkdir(parents=True, exist_ok=True)
        stitched.save(output_path, format="PNG", optimize=True)
        return {
            "width": width,
            "height": height,
            "aspect_ratio": round(width / height, 6),
            "gap": gap,
            "placements": placements,
        }
    finally:
        for image in opened:
            image.close()


def adapter_hashes(adapter_dir: Path) -> dict[str, str]:
    hashes = {}
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        path = adapter_dir / filename
        if not path.is_file():
            raise RuntimeError(f"Adapter 文件缺失：{path}")
        hashes[filename] = sha256_file(path)
    return hashes


def infer_page(
    *,
    model: Any,
    tokenizer: Any,
    torch: Any,
    image_path: Path,
    page_number: int,
    prompt: str,
    inference: dict[str, Any],
    generation_trace: dict[str, Any],
) -> dict[str, Any]:
    generation_trace.clear()
    started = time.perf_counter()
    raw_output = ""
    inference_error = None
    error_traceback = None
    try:
        with torch.inference_mode():
            raw_output = model.infer(
                tokenizer,
                prompt=f"<image>\n{prompt}",
                image_file=str(image_path),
                output_path=str(image_path.parent / "model_scratch"),
                base_size=int(inference["base_size"]),
                image_size=int(inference["image_size"]),
                crop_mode=bool(inference["crop_mode"]),
                save_results=False,
                test_compress=False,
                eval_mode=True,
            )
        if not isinstance(raw_output, str):
            raw_output = str(raw_output or "")
    except Exception as exception:
        inference_error = f"INFERENCE_{type(exception).__name__}: {exception}"
        error_traceback = traceback.format_exc(limit=8)[-8000:]

    parsed = parse_prediction(raw_output)
    normalized = normalize_parsed_resume(parsed.value)
    repetition = repetition_stats(raw_output)
    return {
        "page": page_number,
        "raw_output": raw_output,
        "parsed_output": parsed.value,
        "safe_normalized_output": normalized.value,
        "normalization_actions": normalized.actions,
        "json_parse_ok": parsed.json_parse_ok,
        "raw_schema_valid": parsed.schema_valid,
        "safe_schema_valid": normalized.value is not None,
        "error": inference_error or parsed.error,
        "error_traceback": error_traceback,
        "output_tokens": (
            len(tokenizer.encode(raw_output, add_special_tokens=False))
            if raw_output
            else 0
        ),
        "generation_stop_reason": generation_trace.get("stop_reason"),
        "generated_tokens": generation_trace.get("generated_tokens"),
        "effective_max_new_tokens": generation_trace.get("effective_max_new_tokens"),
        "truncated": bool(generation_trace.get("limit_reached")),
        "repetition": repetition,
        "latency_seconds": round(time.perf_counter() - started, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="使用抽取 Adapter 对完整简历长图生成一份 JSON"
    )
    parser.add_argument("input", type=Path, help="真实 PDF 或图片路径")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--prompt-config", type=Path, default=DEFAULT_PROMPT_CONFIG)
    parser.add_argument("--prompt-profile", default="json_simple")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--pdf-mode",
        choices=("long", "pages"),
        default="long",
        help="long=全部页面纵向拼接后推理一次；pages=历史逐页诊断模式",
    )
    parser.add_argument(
        "--page-gap",
        type=int,
        default=0,
        help="额外页间距；默认0以保留PDF原始页面几何，页面自身页边距已提供视觉分隔",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--show",
        action="store_true",
        help="在终端额外打印每页安全规范化后的 JSON",
    )
    args = parser.parse_args()
    if args.dpi < 72 or args.dpi > 300:
        parser.error("--dpi 必须在72到300之间")
    if args.page_gap < 0 or args.page_gap > 512:
        parser.error("--page-gap 必须在0到512之间")

    input_path = args.input.expanduser().resolve()
    input_type = validate_input(input_path)
    adapter_dir = args.adapter_dir.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    config = load_config(config_path)
    baseline = config["baseline"]
    inference = baseline["inference"]
    generation = baseline["generation"]
    prompt, prompt_description = load_prompt_profile(
        args.prompt_config.expanduser().resolve(), args.prompt_profile
    )
    hashes = adapter_hashes(adapter_dir)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModel, AutoTokenizer
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    model_path = Path(baseline["base_model"]).resolve()
    dtype_name = str(inference["dtype"])
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(dtype_name)
    if dtype is None:
        raise RuntimeError(f"不支持的 dtype：{dtype_name}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else TASK_ROOT / "runs" / f"real_document_{timestamp}.json"
    )
    if output_path.exists():
        raise RuntimeError(f"输出文件已存在：{output_path}")

    print(f"loading_base_model={model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    base_model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=dtype,
        _attn_implementation=str(inference["attention_implementation"]),
    ).eval().cuda()
    adapter_holder = PeftModel.from_pretrained(
        base_model, adapter_dir, is_trainable=False
    ).eval()
    model = adapter_holder.get_base_model().eval()
    generation_trace = install_generation_guard(
        model, tokenizer, generation, torch
    )
    print(f"loaded_adapter={adapter_dir}")

    model_inputs: list[dict[str, Any]] = []
    pdf_page_count = 1
    long_image: dict[str, Any] | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="resume_real_infer_") as temporary:
            temporary_dir = Path(temporary)
            if input_type == "pdf":
                rendered_pages = render_pdf_pages(input_path, temporary_dir, args.dpi)
                pdf_page_count = len(rendered_pages)
                if args.pdf_mode == "long":
                    long_image_path = temporary_dir / "complete_resume_long.png"
                    long_image = stitch_pages_vertically(
                        rendered_pages, long_image_path, gap=args.page_gap
                    )
                    image_paths = [long_image_path]
                else:
                    image_paths = rendered_pages
            else:
                image_paths = [input_path]
            print(f"pdf_page_count={pdf_page_count}")
            print(f"model_input_count={len(image_paths)}")
            print(f"pdf_mode={args.pdf_mode if input_type == 'pdf' else 'single_image'}")
            if long_image:
                print(
                    f"long_image_size={long_image['width']}x{long_image['height']} "
                    f"aspect_ratio={long_image['aspect_ratio']} gap={long_image['gap']}"
                )
            torch.cuda.reset_peak_memory_stats()
            for input_index, image_path in enumerate(image_paths, start=1):
                result = infer_page(
                    model=model,
                    tokenizer=tokenizer,
                    torch=torch,
                    image_path=image_path,
                    page_number=input_index,
                    prompt=prompt,
                    inference=inference,
                    generation_trace=generation_trace,
                )
                result["model_input_index"] = input_index
                with Image.open(image_path) as input_image:
                    result["input_image_size"] = list(input_image.size)
                model_inputs.append(result)
                print(
                    f"input={input_index}/{len(image_paths)} "
                    f"json={result['json_parse_ok']} "
                    f"raw_schema={result['raw_schema_valid']} "
                    f"safe_schema={result['safe_schema_valid']} "
                    f"tokens={result['output_tokens']} "
                    f"stop={result['generation_stop_reason']} "
                    f"seconds={result['latency_seconds']:.2f} "
                    f"error={result['error'] or 'none'}"
                )
                torch.cuda.empty_cache()

        report = {
            "version": 1,
            "created_at": utc_now(),
            "source": {
                "path": str(input_path),
                "type": input_type,
                "sha256": sha256_file(input_path),
                "pdf_page_count": pdf_page_count,
                "pdf_mode": args.pdf_mode if input_type == "pdf" else None,
                "pdf_render_dpi": args.dpi if input_type == "pdf" else None,
                "long_image": long_image,
            },
            "model": {
                "base_model": str(model_path),
                "adapter_dir": str(adapter_dir),
                "adapter_sha256": hashes,
                "prompt_profile": args.prompt_profile,
                "prompt_description": prompt_description,
                "generation": generation,
                "physical_gpu": args.device,
                "gpu_name": torch.cuda.get_device_name(0),
            },
            "summary": {
                "pdf_pages": pdf_page_count,
                "model_inputs": len(model_inputs),
                "json_parse_outputs": sum(item["json_parse_ok"] for item in model_inputs),
                "raw_schema_outputs": sum(item["raw_schema_valid"] for item in model_inputs),
                "safe_schema_outputs": sum(item["safe_schema_valid"] for item in model_inputs),
                "truncated_outputs": sum(item["truncated"] for item in model_inputs),
                "peak_gpu_memory_mb": round(
                    torch.cuda.max_memory_allocated() / 1024 / 1024, 2
                ),
            },
            "model_inputs": model_inputs,
        }
        write_json(output_path, report)
        if args.show:
            for item in model_inputs:
                print(f"\n=== 模型输入 {item['model_input_index']} 的安全规范化 JSON ===")
                print(
                    json.dumps(
                        item["safe_normalized_output"], ensure_ascii=False, indent=2
                    )
                )
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        print(f"report={output_path}")
        if not any(item["safe_schema_valid"] for item in model_inputs):
            print("REAL_DOCUMENT_INFERENCE_FAILED")
            return 2
        print("REAL_DOCUMENT_INFERENCE_OK")
        return 0
    finally:
        del model, adapter_holder, base_model, tokenizer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
