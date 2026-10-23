"""Render every PDF page into one ordered image, with explicit resource limits."""
import os
import math
from PIL import Image


def render_document(pdf_path: str, output_path: str) -> None:
    if not pdf_path.lower().endswith(".pdf"):
        from src.api.upload_v2 import render_image
        render_image(pdf_path, output_path)
        return
    import fitz
    max_pages = int(os.getenv("RESUME_PDF_MAX_PAGES", "12"))
    max_pixels = int(os.getenv("RESUME_PDF_MAX_PIXELS", "40000000"))
    with fitz.open(pdf_path) as doc:
        if not 0 < len(doc) <= max_pages:
            raise ValueError(f"PDF页数超限，最多支持{max_pages}页")
        dimensions = [(math.ceil(p.rect.width * 2), math.ceil(p.rect.height * 2)) for p in doc]
        width = max(w for w, _ in dimensions)
        height = sum(h for _, h in dimensions)
        if width * height > max_pixels:
            raise ValueError("PDF长图尺寸超限，请缩短文档")
        canvas = Image.new("RGB", (width, height), "white")
        offset = 0
        for page in doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csRGB, alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            canvas.paste(image, (0, offset))
            offset += pix.height
        canvas.save(output_path, "PNG")
