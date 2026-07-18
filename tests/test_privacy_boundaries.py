import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PrivacyBoundariesTestCase(unittest.TestCase):
    def read_source(self, relative_path: str) -> str:
        return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")

    def test_ocr_text_is_not_written_to_logs(self):
        inference_source = self.read_source("src/stage2_vision/vlm_inference.py")
        router_source = self.read_source("src/stage2_vision/router.py")

        self.assertNotIn("raw_text[:5000]", inference_source)
        self.assertNotIn("clean_text[:3000]", router_source)
        self.assertNotIn("S2 → S3 输入内容", router_source)

    def test_model_raw_output_is_not_returned_or_logged(self):
        decision_source = self.read_source("src/stage3_decision/decision_agent.py")

        self.assertNotIn('"raw_output"', decision_source)
        self.assertNotIn("原始输出:\\n", decision_source)

    def test_server_paths_are_not_interpolated_into_logs_or_errors(self):
        router_source = self.read_source("src/stage2_vision/router.py")
        extractor_source = self.read_source("src/stage1_recall/extractor.py")
        client_source = self.read_source("src/api/services/ocr_client.py")

        self.assertNotIn('logger.error(f"图片不存在: {image_path}")', router_source)
        self.assertNotIn('detail=f"图片不存在: {image_path}"', router_source)
        self.assertNotIn("({pdf_path})", extractor_source)
        self.assertNotIn("极速 OCR 模式): {image_path}", client_source)

    def test_exception_values_are_not_written_to_gateway_logs(self):
        gateway_source = self.read_source("src/api/main.py")
        faiss_source = self.read_source("src/stage1_recall/faiss_engine.py")
        vectorizer_source = self.read_source("src/stage1_recall/vectorizer.py")

        self.assertNotIn("流水线异常] {e}", gateway_source)
        self.assertNotIn("request_id={request_id}: {exc}", gateway_source)
        self.assertNotIn("batch_id={batch_id}: {e}", gateway_source)
        self.assertNotIn("CPU 模式: {e}", faiss_source)
        self.assertNotIn("模型加载失败: {e}", vectorizer_source)


if __name__ == "__main__":
    unittest.main()
