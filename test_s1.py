import os
from src.stage1_recall.extractor import PDFExtractor
from src.stage1_recall.vectorizer import ResumeVectorizer
from src.stage1_recall.faiss_engine import FAISSEngine
from src.utils.logger import logger

def test_stage_1():
    # 1. 实例化三大件
    logger.info("=== 启动 S1 单测 ===")
    extractor = PDFExtractor()
    vectorizer = ResumeVectorizer()
    # 注意：第一次测如果没有 GPU FAISS，可以把 use_gpu=False 跑跑看逻辑
    faiss_db = FAISSEngine(dimension=512, use_gpu=True) 

    # 2. 找测试数据
    raw_dir = "data/raw_resumes"
    pdf_files = [f for f in os.listdir(raw_dir) if f.endswith('.pdf')]
    if not pdf_files:
        logger.error(f"请先在 {raw_dir} 放几个 PDF 再来测！")
        return

    # 3. 极速提取与入库
    texts = []
    doc_ids = []
    for pdf_name in pdf_files:
        pdf_path = os.path.join(raw_dir, pdf_name)
        text = extractor.extract_text(pdf_path)
        if text:
            texts.append(text)
            doc_ids.append(pdf_name)
            logger.info(f"📄 成功提取: {pdf_name} (字数: {len(text)})")

    if texts:
        logger.info("🚀 开始向量化...")
        vectors = vectorizer.encode(texts)
        vectors_np = vectors.cpu().numpy() if hasattr(vectors, 'cpu') else vectors.numpy()
        
        logger.info("📥 开始打入 FAISS 库...")
        faiss_db.build_index(vectors_np, doc_ids)

    # 4. 模拟一段 JD 进行检索
    fake_jd = "我们需要一个熟练掌握 Python、熟悉 Linux 服务器部署、懂大模型优先的后端开发工程师。"
    logger.info(f"\n🔍 模拟 HR 搜索: {fake_jd}")
    
    jd_vector = vectorizer.encode([fake_jd])
    jd_vector_np = jd_vector.cpu().numpy() if hasattr(jd_vector, 'cpu') else jd_vector.numpy()
    
    # 搜索 Top 2
    results = faiss_db.search(jd_vector_np, top_k=2)
    logger.info(f"🏆 检索结果: {results}")

if __name__ == "__main__":
    test_stage_1()