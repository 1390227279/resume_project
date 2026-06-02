# -*- coding: utf-8 -*-
"""OCR 调试脚本 — 上传到服务器 /root/resume-project/scripts/ 运行"""
import os, sys, base64, json, time
import requests
import fitz

PDF_PATH = "/root/resume-project/data/raw_resumes/程序员.pdf"
OLLAMA_URL = "http://localhost:11434/api/generate"

doc = fitz.open(PDF_PATH)
print(f"PDF 页数: {len(doc)}")

# === 1. 检查 PDF 是否有嵌入文本 ===
page0 = doc.load_page(0)
raw_text = page0.get_text()
print(f"第1页嵌入文本长度: {len(raw_text)}")
if raw_text.strip():
    print(f"文本前200字: {raw_text.strip()[:200]}")
else:
    print("!! 这是纯图片 PDF，无嵌入文本层 !!")

# === 2. 渲染第1页为图片，分别测试整页和顶部裁剪 ===
scale = 2.0
pix = page0.get_pixmap(matrix=fitz.Matrix(scale, scale))
from PIL import Image
full_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

# 裁剪顶部 30% (照片+姓名区域)
crop_h = int(pix.height * 0.30)
header_img = full_img.crop((0, 0, pix.width, crop_h))

def ocr_image(img, label):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode()

    print(f"\n--- OCR: {label} ({img.width}x{img.height}) ---")
    t0 = time.time()
    r = requests.post(OLLAMA_URL, json={
        "model": "deepseek-ocr",
        "prompt": "<|grounding|>Convert the document to markdown.",
        "images": [b64],
        "stream": False,
        "options": {"num_predict": 16384}
    }, timeout=120)
    dt = time.time() - t0
    result = r.json()
    text = result.get("response", "")
    print(f"耗时: {dt:.1f}s, 输出长度: {len(text)} 字符")
    print(text[:1500])
    print("---")
    return text

import io

# === 3. OCR 整页 ===
ocr_image(full_img, "第1页整页")

# === 4. OCR 顶部裁剪 (只含 header) ===
ocr_image(header_img, "第1页顶部30% (header)")

print("\n=== 调试完毕 ===")
