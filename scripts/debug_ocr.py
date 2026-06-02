# -*- coding: utf-8 -*-
"""
OCR 调试工具 — 用于诊断简历 PDF 的 OCR 质量

用法:
  python scripts/debug_ocr.py /path/to/resume.pdf           # 完整诊断
  python scripts/debug_ocr.py /path/to/resume.pdf --pages 1  # 仅诊断第 1 页
  python scripts/debug_ocr.py /path/to/resume.pdf --no-crop  # 跳过裁剪对比
"""

import argparse
import os
import sys
import base64
import io
import time

import fitz
import requests
from PIL import Image

# ── 配置 ───────────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "deepseek-ocr"
DEFAULT_SCALE = 2.0
CROP_RATIO = 0.30  # 裁剪顶部比例

# ── 颜色输出 ───────────────────────────────────────────────
RED = "\033[0;31m"
GREEN = "\033[0;32m"
YELLOW = "\033[1;33m"
BLUE = "\033[0;34m"
BOLD = "\033[1m"
NC = "\033[0m"


def ocr_image(img: Image.Image, label: str = "") -> dict:
    """对单张图片执行 Ollama OCR 并返回耗时和文本"""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode()

    payload = {
        "model": MODEL_NAME,
        "prompt": "<|grounding|>Convert the document to markdown.",
        "images": [b64],
        "stream": False,
        "options": {"num_predict": 16384},
    }

    t0 = time.time()
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        result = resp.json()
        text = result.get("response", "")
    except Exception as e:
        text = f"[OCR 请求失败] {e}"
    dt = time.time() - t0

    return {"text": text, "time": dt, "label": label, "size": f"{img.width}x{img.height}"}


def format_result(r: dict) -> str:
    """格式化 OCR 结果为可读输出"""
    text_preview = r["text"][:600].replace("\n", "\n    ")
    return (
        f"  {BLUE}目标:{NC} {r['label']} | "
        f"{BLUE}尺寸:{NC} {r['size']} | "
        f"{BLUE}耗时:{NC} {r['time']:.1f}s | "
        f"{BLUE}长度:{NC} {len(r['text'])} 字符\n"
        f"  {BLUE}内容预览:{NC}\n    {text_preview}"
        + ("\n    ..." if len(r["text"]) > 600 else "")
    )


def diagnose_pdf(pdf_path: str, target_page: int = None, do_crop: bool = True):
    """对一份 PDF 简历执行完整诊断"""
    if not os.path.exists(pdf_path):
        print(f"{RED}错误:{NC} 找不到文件: {pdf_path}")
        sys.exit(1)

    print(f"\n{'═' * 60}")
    print(f"  {BOLD}🔍 Nexus Core OCR 诊断工具{NC}")
    print(f"  PDF: {os.path.basename(pdf_path)}")
    print(f"  模型: {MODEL_NAME}")
    print(f"{'═' * 60}")

    # ── 1. 打开 PDF ────────────────────────────────────────
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    pages_to_check = [target_page - 1] if target_page else range(total_pages)

    print(f"\n  PDF 总页数: {total_pages}")
    if target_page:
        print(f"  诊断页: 第 {target_page} 页")
    print()

    for page_idx in pages_to_check:
        page_num = page_idx + 1
        page = doc.load_page(page_idx)
        print(f"{'─' * 50}")
        print(f"  {BOLD}📄 第 {page_num}/{total_pages} 页{NC}")
        print(f"{'─' * 50}")

        # ── 2. 检查嵌入式文本层 ─────────────────────────────
        print(f"\n  {YELLOW}[步骤 1]{NC} 检查嵌入式文本层...")
        embed_text = page.get_text().strip()
        if embed_text:
            preview = embed_text[:200].replace("\n", "\\n")
            print(f"  {GREEN} ✅ 存在嵌入文本{NC} (长度: {len(embed_text)} 字符)")
            print(f"     前 200 字: {preview}...")
        else:
            print(f"  {RED} ⚠️  无嵌入文本层 — 这是纯图片扫描件！{NC}")
            print(f"     必须依赖 OCR 引擎提取文字。")

        # ── 3. 整页 OCR ─────────────────────────────────────
        print(f"\n  {YELLOW}[步骤 2]{NC} 整页 OCR (scale={DEFAULT_SCALE})...")
        pix = page.get_pixmap(matrix=fitz.Matrix(DEFAULT_SCALE, DEFAULT_SCALE))
        full_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        full_result = ocr_image(full_img, f"P{page_num} 整页")
        print(format_result(full_result))

        # ── 4. 顶部裁剪对比（可选）──────────────────────────
        if do_crop:
            print(f"\n  {YELLOW}[步骤 3]{NC} 顶部 {int(CROP_RATIO * 100)}% 裁剪 OCR (照片/姓名区域)...")
            crop_h = int(pix.height * CROP_RATIO)
            header_img = full_img.crop((0, 0, pix.width, crop_h))
            header_result = ocr_image(header_img, f"P{page_num} 顶部裁剪")
            print(format_result(header_result))

    doc.close()

    # ── 5. 总结 ─────────────────────────────────────────────
    print(f"\n{'═' * 60}")
    print(f"  {BOLD}📊 诊断小结{NC}")
    print(f"{'═' * 60}")
    print(f"  - 整页 OCR 耗时反映模型推理速度，单页通常 10-30 秒。")
    print(f"  - 如果嵌入文本为空但 OCR 质量差，考虑提高 scale 参数。")
    print(f"  - 如果局部裁剪效果明显优于整页，说明模型对长图敏感。")
    print(f"  - 调试参数直接编辑本脚本顶部的 DEFAULT_SCALE / CROP_RATIO。")
    print()


# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Nexus Core OCR 诊断工具 — 分析简历 PDF 的 OCR 质量",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/debug_ocr.py data/raw_resumes/程序员.pdf
  python scripts/debug_ocr.py ~/my_resume.pdf --pages 2
  python scripts/debug_ocr.py test.pdf --no-crop
        """,
    )
    parser.add_argument("pdf", nargs="?", help="简历 PDF 文件路径")
    parser.add_argument("--pages", type=int, default=None, help="仅诊断指定页码（从 1 开始）")
    parser.add_argument("--no-crop", action="store_true", help="跳过顶部裁剪对比")
    args = parser.parse_args()

    if not args.pdf:
        parser.print_help()
        print(f"\n{YELLOW}提示:{NC} 请指定一个 PDF 文件路径。")
        sys.exit(1)

    diagnose_pdf(args.pdf, target_page=args.pages, do_crop=not args.no_crop)
