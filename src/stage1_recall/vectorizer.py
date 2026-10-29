import os
import torch
from sentence_transformers import SentenceTransformer
from src.utils.logger import logger

class ResumeVectorizer:
    def __init__(self, model_name_or_path: str = "BAAI/bge-small-zh-v1.5"):
        local_path = os.path.abspath(os.path.join(os.path.dirname(__file__), f"../../models/{model_name_or_path.split('/')[-1]}"))
        actual_path = local_path if os.path.exists(local_path) else model_name_or_path
        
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
                for offset in range(0, len(tokens), budget):
                    chunk = tokenizer.decode(tokens[offset:offset + budget], skip_special_tokens=False,
                                             clean_up_tokenization_spaces=False)
                    if len(tokenizer.encode(chunk, add_special_tokens=False, truncation=False, verbose=False)) > budget:
                        raise ValueError("岗位文本无法安全分块，请精简异常字符后重试")
                    chunks.append(chunk)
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
