import os
import torch
from sentence_transformers import SentenceTransformer
from src.utils.logger import logger

class ResumeVectorizer:
    def __init__(self, model_name_or_path: str = "BAAI/bge-small-zh-v1.5"):
        local_path = os.path.abspath(os.path.join(os.path.dirname(__file__), f"../../models/{model_name_or_path.split('/')[-1]}"))
        actual_path = os.getenv("RESUME_BGE_MODEL") or (local_path if os.path.exists(local_path) else model_name_or_path)
        
        self.device = os.getenv("RESUME_RECALL_DEVICE", "cpu")
        
        try:
            logger.info(f"⏳ [S1] 正在加载 BGE 向量模型至 {self.device}...")
            self.model = SentenceTransformer(actual_path, device=self.device)
            self.model.max_seq_length = 512 
            logger.info("✅ [S1] BGE 向量模型加载完毕！")
        except Exception as e:
            logger.error(
                f"❌ [S1] BGE 模型加载失败: "
                f"error_type={type(e).__name__}"
            )
            raise

    def chunk_text(self, text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
        """
        滑动窗口切片机制：将单篇长简历切分为重叠的低噪文本块
        """
        chunks = []
        if not text:
            return chunks
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start += (chunk_size - overlap)
            if start >= len(text) or end >= len(text):
                break
        return chunks

    def encode(self, texts: list[str]) -> torch.Tensor:
        """
        保持原契约不变：标准编码接口（主要服务于 JD 向量化）
        """
        if not texts:
            return torch.empty(0)
        tokenizer = self.model.tokenizer
        budget = self.model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
        chunks, ranges = [], []
        for text in texts:
            tokens = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
            start = len(chunks)
            if len(tokens) <= budget:
                chunks.append(text)
            else:
                # Slice original characters, not decoded WordPieces: a window
                # beginning with ##suffix can expand when encoded again.
                cursor = 0
                while cursor < len(text):
                    low, high, end = cursor + 1, len(text), cursor
                    while low <= high:
                        middle = (low + high) // 2
                        count = len(tokenizer.encode(text[cursor:middle], add_special_tokens=False,
                                                     truncation=False, verbose=False))
                        if count <= budget:
                            end, low = middle, middle + 1
                        else:
                            high = middle - 1
                    if end == cursor:
                        raise ValueError("岗位文本包含无法安全编码的字符")
                    chunks.append(text[cursor:end])
                    cursor = end
            ranges.append((start, len(chunks)))
        with torch.no_grad():
            embeddings = self.model.encode(
                chunks,
                batch_size=32, 
                show_progress_bar=False, 
                normalize_embeddings=True 
            )
        vectors = torch.tensor(embeddings, device=self.device)
        return torch.stack([
            vectors[start] if end - start == 1 else
            torch.nn.functional.normalize(vectors[start:end].mean(dim=0), dim=0)
            for start, end in ranges
        ])

    def encode_resumes(self, resumes: list[str], doc_ids: list[str]) -> tuple[list, list]:
        """
        🚀 升级机制：批量长简历分块编码器
        同时返回：所有分块的特征向量矩阵（Numpy） 和 1-to-N 展开映射后的文件名列表
        """
        all_chunks = []
        expanded_doc_ids = []
        
        for text, doc_id in zip(resumes, doc_ids):
            chunks = self.chunk_text(text)
            if not chunks:
                continue
            all_chunks.extend(chunks)
            expanded_doc_ids.extend([doc_id] * len(chunks)) # 一个 resume_id 对应其所有的子分块
            
        if not all_chunks:
            return None, None
            
        with torch.no_grad():
            embeddings = self.model.encode(
                all_chunks,
                batch_size=64,
                show_progress_bar=False,
                normalize_embeddings=True
            )
        return embeddings, expanded_doc_ids
