import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from src.stage1_recall.faiss_engine import FAISSEngine
except ModuleNotFoundError as error:
    if error.name != "faiss":
        raise
    FAISSEngine = None


@unittest.skipIf(FAISSEngine is None, "当前 Python 环境未安装 faiss")
class FAISSPersistenceTestCase(unittest.TestCase):
    def test_index_and_internal_ids_survive_restart(self):
        vectors = np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = str(Path(temp_dir) / "faiss_index.bin")
            engine = FAISSEngine(dimension=3, use_gpu=False)
            engine.build_index(vectors, ["RESUME_A.pdf", "RESUME_B.pdf"])
            engine.save_index(index_path)

            restored = FAISSEngine(dimension=3, use_gpu=False)
            restored.load_index(index_path)

            self.assertEqual(restored.index.ntotal, 2)
            self.assertEqual(restored.doc_ids, ["RESUME_A.pdf", "RESUME_B.pdf"])
            result = restored.search(vectors[:1], top_k=1)
            self.assertEqual(result[0]["resume_id"], "RESUME_A.pdf")

    def test_load_rejects_mismatched_internal_id_count(self):
        vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = str(Path(temp_dir) / "faiss_index.bin")
            engine = FAISSEngine(dimension=2, use_gpu=False)
            engine.build_index(vectors, ["RESUME_A.pdf"])
            engine.save_index(index_path)

            metadata_path = Path(f"{index_path}.meta.json")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["doc_ids"] = []
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

            restored = FAISSEngine(dimension=2, use_gpu=False)
            with self.assertRaisesRegex(ValueError, "数量不一致"):
                restored.load_index(index_path)

    def test_build_rejects_vector_and_id_count_mismatch(self):
        engine = FAISSEngine(dimension=2, use_gpu=False)
        vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "数量不一致"):
            engine.build_index(vectors, [])

    def test_remove_document_rebuilds_index_without_target_vectors(self):
        vectors = np.asarray(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        engine = FAISSEngine(dimension=2, use_gpu=False)
        engine.build_index(
            vectors,
            ["RESUME_A.pdf", "RESUME_A.pdf", "RESUME_B.pdf"],
        )

        removed = engine.remove_documents(["RESUME_A.pdf"])

        self.assertEqual(removed, 2)
        self.assertEqual(engine.doc_ids, ["RESUME_B.pdf"])
        self.assertEqual(engine.index.ntotal, 1)
        result = engine.search(vectors[2:], top_k=1)
        self.assertEqual(result[0]["resume_id"], "RESUME_B.pdf")


if __name__ == "__main__":
    unittest.main()
