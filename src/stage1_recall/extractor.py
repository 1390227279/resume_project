import fitz  # PyMuPDF
import re
from src.utils.logger import logger

class PDFExtractor:
    def __init__(self):
        logger.info("🔧 [S1] PDF 提取器初始化就绪")

    def extract_text(self, pdf_path: str) -> str:
        """
        从 PDF 中极速提取纯文本，并进行基础脱水清洗
        """
        try:
            doc = fitz.open(pdf_path)
            full_text = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                # 仅提取文本块，忽略图片和复杂排版
                text = page.get_text("text")
                full_text.append(text)
                
            raw_text = "\n".join(full_text)
            
            # 核心机制：正则脱水，剔除导致向量模型注意力分散的无意义字符
            # 1. 把多个连续换行/空格替换为单个空格
            clean_text = re.sub(r'\s+', ' ', raw_text)
            # 2. 去除首尾空白
            clean_text = clean_text.strip()
            
            if not clean_text:
                logger.warning(f"⚠️ [S1] 提取到空文本，可能为纯图片 PDF: {pdf_path}")
            
            return clean_text
            
        except Exception as e:
            logger.error(f"❌ [S1] PDF 提取失败 ({pdf_path}): {e}")
            return ""