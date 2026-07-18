import faiss
import numpy as np
from typing import List, Dict
from src.utils.logger import logger

class FAISSEngine:
    def __init__(self, dimension: int = 512, use_gpu: bool = True):
        self.dimension = dimension
        self.use_gpu = use_gpu and faiss.get_num_gpus() > 0
        self.index = None
        self.doc_ids = []  # 扁平化维护所有分块对应的 parent_id 映射
        self._init_index()

    def _init_index(self):
        cpu_index = faiss.IndexFlatIP(self.dimension)
        if self.use_gpu:
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                logger.info("✅ [S1] FAISS GPU 索引初始化完毕")
            except Exception as e:
                logger.warning(
                    f"⚠️ [S1] FAISS GPU 初始化失败，降级为 CPU 模式: "
                    f"error_type={type(e).__name__}"
                )
                self.index = cpu_index
        else:
            self.index = cpu_index
            logger.info("✅ [S1] FAISS CPU 索引初始化完毕")

    def build_index(self, vectors: np.ndarray, ids: List[str]):
        """
        将扁平化后的全部分块向量刻入索引
        """
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"向量维度不匹配: 期望 {self.dimension}, 实际 {vectors.shape[1]}")
            
        self.doc_ids.extend(ids)
        faiss_vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index.add(faiss_vectors)
        logger.info(f"📥 [S1] 成功向 FAISS 添加 {len(ids)} 个文本分块，当前库内总片段数: {self.index.ntotal}")

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Dict]:
        """
        🚀 升级机制：基于 Max-Pooling 的分块去重聚合检索
        """
        if self.index.ntotal == 0:
            logger.warning("⚠️ [S1] FAISS 库为空，无法检索！")
            return []
            
        # 核心防弹设计：由于简历被切片，为了防止单人多块霸榜，强行扩大 5 倍召回范围
        search_k = min(top_k * 5, self.index.ntotal)
        faiss_query = np.ascontiguousarray(query_vector, dtype=np.float32)
        
        distances, indices = self.index.search(faiss_query, search_k)
        
        # 实施 Max-Pooling 融合：resume_id -> 最高得分
        id_to_max_score = {}
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.doc_ids):
                resume_id = self.doc_ids[idx]
                score = float(dist)
                # 仅保留该候选人所有分块中匹配度最高的那一个分数
                if resume_id not in id_to_max_score or score > id_to_max_score[resume_id]:
                    id_to_max_score[resume_id] = score
                    
        # 重新排序并截取用户要求的精准前 Top-K 人数
        sorted_results = sorted(id_to_max_score.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for resume_id, score in sorted_results[:top_k]:
            results.append({
                "resume_id": resume_id,
                "score": score
            })
            
        return results
