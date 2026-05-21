import faiss
import numpy as np
from typing import List, Dict
from src.utils.logger import logger

class FAISSEngine:
    def __init__(self, dimension: int = 512, use_gpu: bool = True):
        self.dimension = dimension
        self.use_gpu = use_gpu and faiss.get_num_gpus() > 0
        self.index = None
        self.doc_ids = []  # FAISS 只认数字，我们需要一个列表把数字索引映射回文件名
        
        self._init_index()

    def _init_index(self):
        """初始化内积索引 (IndexFlatIP)，对于已归一化的向量，内积等同于余弦相似度"""
        cpu_index = faiss.IndexFlatIP(self.dimension)
        
        if self.use_gpu:
            try:
                # 尝试将索引放到 GPU 上加速
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                logger.info("✅ [S1] FAISS GPU 索引初始化完毕")
            except Exception as e:
                logger.warning(f"⚠️ [S1] FAISS GPU 初始化失败，降级为 CPU 模式: {e}")
                self.index = cpu_index
        else:
            self.index = cpu_index
            logger.info("✅ [S1] FAISS CPU 索引初始化完毕")

    def build_index(self, vectors: np.ndarray, ids: List[str]):
        """
        将一批向量刻入显存
        """
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"向量维度不匹配: 期望 {self.dimension}, 实际 {vectors.shape[1]}")
            
        # 记录映射关系
        start_idx = len(self.doc_ids)
        self.doc_ids.extend(ids)
        
        # FAISS 强制要求 float32 格式
        faiss_vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index.add(faiss_vectors)
        logger.info(f"📥 [S1] 成功向 FAISS 添加 {len(ids)} 条数据，当前总库容: {self.index.ntotal}")

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Dict]:
        """
        毫秒级检索最相似的 Top K 份简历
        """
        if self.index.ntotal == 0:
            logger.warning("⚠️ [S1] FAISS 库为空，无法检索！")
            return []
            
        actual_k = min(top_k, self.index.ntotal)
        faiss_query = np.ascontiguousarray(query_vector, dtype=np.float32)
        
        # 执行检索
        distances, indices = self.index.search(faiss_query, actual_k)
        
        results = []
        # indices[0] 是第一条 query 的检索结果
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.doc_ids):
                results.append({
                    "resume_id": self.doc_ids[idx],
                    "score": float(dist) # 余弦相似度分数
                })
                
        return results