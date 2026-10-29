import json
import os
import base64
import tempfile
from typing import Dict, List

import faiss
import numpy as np

from src.utils.logger import logger


class FAISSEngine:
    def __init__(self, dimension: int = 512, use_gpu: bool = True):
        self.dimension = dimension
        self.use_gpu = use_gpu and os.getenv("RESUME_FAISS_GPU", "0") == "1" and faiss.get_num_gpus() > 0
        self._gpu_resources = None
        self.index = None
        self.doc_ids = []  # 扁平化维护所有分块对应的 parent_id 映射
        self._init_index()

    def _move_to_runtime_device(self, cpu_index):
        if not self.use_gpu:
            return cpu_index
        self._gpu_resources = faiss.StandardGpuResources()
        return faiss.index_cpu_to_gpu(self._gpu_resources, 0, cpu_index)

    def _init_index(self):
        cpu_index = faiss.IndexFlatIP(self.dimension)
        if self.use_gpu:
            try:
                self.index = self._move_to_runtime_device(cpu_index)
                logger.info("✅ [S1] FAISS GPU 索引初始化完毕")
            except Exception as error:
                logger.warning(
                    f"⚠️ [S1] FAISS GPU 初始化失败，降级为 CPU 模式: "
                    f"error_type={type(error).__name__}"
                )
                self.use_gpu = False
                self._gpu_resources = None
                self.index = cpu_index
        else:
            self.index = cpu_index
            logger.info("✅ [S1] FAISS CPU 索引初始化完毕")

    @staticmethod
    def _metadata_path(index_path: str) -> str:
        return f"{index_path}.meta.json"

    def save_index(self, index_path: str) -> None:
        """持久化 FAISS 索引及匿名内部 ID，不保存原始文件名。"""
        if self.index is None:
            raise RuntimeError("FAISS 索引尚未初始化")
        if self.index.ntotal != len(self.doc_ids):
            raise ValueError("FAISS 向量数量与内部 ID 数量不一致")

        parent_dir = os.path.dirname(os.path.abspath(index_path))
        os.makedirs(parent_dir, exist_ok=True)
        metadata_path = self._metadata_path(index_path)
        metadata_temp_path = ""

        cpu_index = (
            faiss.index_gpu_to_cpu(self.index)
            if self.use_gpu
            else self.index
        )
        metadata = {
            "version": 2,
            "dimension": self.dimension,
            "doc_ids": list(self.doc_ids),
            "index_data": base64.b64encode(faiss.serialize_index(cpu_index).tobytes()).decode("ascii"),
        }

        try:
            # Vectors and IDs share one commit point. Never overwrite the
            # legacy binary before committing the new self-contained snapshot.
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=parent_dir,
                                             prefix=".faiss_snapshot_", suffix=".tmp", delete=False) as metadata_file:
                metadata_temp_path = metadata_file.name
                json.dump(metadata, metadata_file, ensure_ascii=True)
                metadata_file.flush()
                os.fsync(metadata_file.fileno())
            os.replace(metadata_temp_path, metadata_path)
        finally:
            if metadata_temp_path and os.path.exists(metadata_temp_path):
                os.remove(metadata_temp_path)

        logger.info(
            f"💾 [S1] FAISS 索引已持久化，向量数量: {self.index.ntotal}"
        )

    def load_index(self, index_path: str) -> None:
        """恢复索引并校验维度、向量数量和匿名内部 ID 映射。"""
        metadata_path = self._metadata_path(index_path)
        if not os.path.isfile(metadata_path):
            raise FileNotFoundError("FAISS 索引或元数据文件不存在")

        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)

        doc_ids = metadata.get("doc_ids")
        if metadata.get("version") == 2:
            payload = base64.b64decode(metadata.get("index_data", ""), validate=True)
            cpu_index = faiss.deserialize_index(np.frombuffer(payload, dtype=np.uint8))
        elif metadata.get("version") == 1:
            if not os.path.isfile(index_path):
                raise FileNotFoundError("FAISS 索引文件不存在")
            cpu_index = faiss.read_index(index_path)
        else:
            raise ValueError("不支持的 FAISS 元数据版本")
        if metadata.get("dimension") != self.dimension or cpu_index.d != self.dimension:
            raise ValueError("FAISS 索引维度与运行配置不一致")
        if not isinstance(doc_ids, list) or not all(
            isinstance(doc_id, str) and doc_id for doc_id in doc_ids
        ):
            raise ValueError("FAISS 内部 ID 元数据不合法")
        if cpu_index.ntotal != len(doc_ids):
            raise ValueError("FAISS 向量数量与内部 ID 数量不一致")

        try:
            self.index = self._move_to_runtime_device(cpu_index)
        except Exception as error:
            logger.warning(
                "⚠️ [S1] FAISS 索引无法恢复到 GPU，降级为 CPU: "
                f"error_type={type(error).__name__}"
            )
            self.use_gpu = False
            self._gpu_resources = None
            self.index = cpu_index
        self.doc_ids = doc_ids
        logger.info(
            f"📂 [S1] FAISS 索引恢复完成，向量数量: {self.index.ntotal}"
        )

    def build_index(self, vectors: np.ndarray, ids: List[str]):
        """
        将扁平化后的全部分块向量刻入索引
        """
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"向量维度不匹配: 期望 {self.dimension}, 实际 {vectors.shape[1]}")
            
        if len(vectors) != len(ids):
            raise ValueError("向量数量与内部 ID 数量不一致")
        faiss_vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index.add(faiss_vectors)
        self.doc_ids.extend(ids)
        logger.info(f"📥 [S1] 成功向 FAISS 添加 {len(ids)} 个文本分块，当前库内总片段数: {self.index.ntotal}")

    def remove_documents(self, resume_ids: List[str]) -> int:
        """删除指定简历的全部向量，并保持 doc_ids 与索引严格对齐。"""
        targets = set(resume_ids)
        if not targets or self.index.ntotal == 0:
            return 0

        keep_positions = [
            position
            for position, resume_id in enumerate(self.doc_ids)
            if resume_id not in targets
        ]
        removed_count = len(self.doc_ids) - len(keep_positions)
        if removed_count == 0:
            return 0

        cpu_index = (
            faiss.index_gpu_to_cpu(self.index)
            if self.use_gpu
            else self.index
        )
        all_vectors = np.empty(
            (cpu_index.ntotal, self.dimension),
            dtype=np.float32,
        )
        cpu_index.reconstruct_n(0, cpu_index.ntotal, all_vectors)

        rebuilt_cpu_index = faiss.IndexFlatIP(self.dimension)
        if keep_positions:
            kept_vectors = np.ascontiguousarray(
                all_vectors[keep_positions],
                dtype=np.float32,
            )
            rebuilt_cpu_index.add(kept_vectors)

        try:
            self.index = self._move_to_runtime_device(rebuilt_cpu_index)
        except Exception as error:
            logger.warning(
                "FAISS 删除后无法恢复到 GPU，降级为 CPU: "
                f"error_type={type(error).__name__}"
            )
            self.use_gpu = False
            self._gpu_resources = None
            self.index = rebuilt_cpu_index
        self.doc_ids = [
            self.doc_ids[position]
            for position in keep_positions
        ]
        logger.info(
            f"[S1] 已删除 {removed_count} 个向量，"
            f"当前库内总片段数: {self.index.ntotal}"
        )
        return removed_count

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
