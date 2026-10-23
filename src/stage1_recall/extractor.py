import os
import re

import fitz  # PyMuPDF

from src.utils.logger import logger

class PDFExtractor:
    def __init__(self):
        logger.info("🔧 PDF 提取器初始化就绪 (已启用 Blocks 视觉布局感知)")

    def extract_text(self, pdf_path: str) -> str:
        """
        从 PDF 中极速提取纯文本，并进行基础脱水清洗。
        引入了视觉版块排序，完美解决双栏/三栏排版的串行乱码问题。
        """
        resume_id = os.path.basename(pdf_path)
        try:
            doc = fitz.open(pdf_path)
            full_text = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                # 🚀 核心改动：不再使用粗暴的 "text"，改用 "blocks" 模式并开启自动排序
                blocks = page.get_text("blocks", sort=True)
                
                for b in blocks:
                    # PyMuPDF also emits image metadata as blocks (type 1).
                    # It is not native resume text and must never enter Stage1.
                    if len(b) > 6 and b[6] != 0:
                        continue
                    # blocks 返回的元组中，索引 4 是具体的文本字符串
                    block_text = b[4].strip()
                    if block_text:
                        full_text.append(block_text)
                        
            # 将按视觉逻辑排序好的文本块拼接起来
            raw_text = "\n".join(full_text)
            
            # 核心机制：正则脱水，剔除导致向量模型注意力分散的无意义字符
            # 1. 把多个连续换行/空格替换为单个空格
            clean_text = re.sub(r'\s+', ' ', raw_text)
            # 2. 去除首尾空白
            clean_text = clean_text.strip()
            
            if not clean_text:
                logger.warning(f"⚠️ [S1] 提取到空文本: resume_id={resume_id}")
                
            return clean_text
            
        except Exception as e:
            logger.error(
                f"❌ [S1] PDF 提取失败: resume_id={resume_id}, "
                f"error_type={type(e).__name__}"
            )
            return ""
