import os
import torch
from sentence_transformers import SentenceTransformer
from src.utils.logger import logger

class ResumeVectorizer:
    def __init__(self, model_name_or_path: str = "BAAI/bge-small-zh-v1.5"):
        """
        加载 BGE 向量模型。在离线服务器上，建议将路径指向本地 models 文件夹
        """
        # 如果下载了本地模型，优先走本地路径
        local_path = os.path.abspath(os.path.join(os.path.dirname(__file__), f"../../models/{model_name_or_path.split('/')[-1]}"))
        actual_path = local_path if os.path.exists(local_path) else model_name_or_path
        
        # 强制走 CUDA:0，不与 Qwen (CUDA:1) 抢资源
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        
        try:
            logger.info(f"⏳ [S1] 正在加载 BGE 向量模型至 {self.device}...")
            self.model = SentenceTransformer(actual_path, device=self.device)
            # 启用模型自身的 L2 归一化，方便后续直接计算余弦相似度
            self.model.max_seq_length = 512 
            logger.info("✅ [S1] BGE 向量模型加载完毕！")
        except Exception as e:
            logger.error(f"❌ [S1] BGE 模型加载失败: {e}")
            raise e

    def encode(self, texts: list[str]) -> torch.Tensor:
        """
        将文本数组批量转化为高维向量
        """
        if not texts:
            return torch.empty(0)
            
        with torch.no_grad():
            # encode 返回 numpy array，我们转换为 tensor 方便主网关统一处理
            embeddings = self.model.encode(
                texts, 
                batch_size=32, 
                show_progress_bar=False, 
                normalize_embeddings=True # 强迫输出归一化向量
            )
        return torch.tensor(embeddings, device=self.device)