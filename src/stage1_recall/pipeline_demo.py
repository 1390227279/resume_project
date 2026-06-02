import time
import os
from src.stage1_recall.extractor import PDFExtractor
from src.stage1_recall.vectorizer import ResumeVectorizer
from src.stage1_recall.faiss_engine import FAISSEngine

def main():
    print("="*60)
    print("🚀 [真实兵马演练] S1 物理链路全量端到端交互测试")
    print("="*60)

    # 定位到真实的本地简历目录
    resume_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/raw_resumes"))
    
    if not os.path.exists(resume_dir):
        print(f"🛑 找不到数据目录: {resume_dir}")
        return

    # 扫描目录下所有的 pdf 文件，此时它会精准捕获你的 `程序员.pdf`
    pdf_files = [f for f in os.listdir(resume_dir) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"🛑 测试中止：{resume_dir} 目录下为空！")
        return

    print(f"[数据发现] 找到 {len(pdf_files)} 份物理 PDF 简历，准备启动引擎...")

    # ==========================================
    # 1. 引擎冷启动
    # ==========================================
    t_init = time.time()
    extractor = PDFExtractor()
    vectorizer = ResumeVectorizer() 
    faiss_engine = FAISSEngine(dimension=512, use_gpu=True)
    print(f"\n[系统启动] 引擎加载完成，耗时: {time.time() - t_init:.2f} 秒\n")

    # ==========================================
    # 2. 真实 PDF 文本剥离
    # ==========================================
    texts = []
    doc_ids = []
    
    t_ext = time.time()
    print("[阶段 1: 物理拆解] 正在用 Blocks 模式剥离 PDF 文本...")
    for pdf_file in pdf_files:
        pdf_path = os.path.join(resume_dir, pdf_file)
        text = extractor.extract_text(pdf_path)
        if text:
            texts.append(text)
            doc_ids.append(pdf_file)
            print(f"  ├─ 成功提取: {pdf_file} (总长度: {len(text)} 字)")
        else:
            print(f"  ├─ 提取失败/纯图片: {pdf_file} (已自动跳过)")
            
    if not texts:
        print("🛑 致命错误：所有 PDF 均未提取到有效文本！")
        return

    # ==========================================
    # 3. 真实向量切片与入库
    # ==========================================
    t_vec = time.time()
    print("\n[阶段 2: 高维铸造与入库] 正在执行滑窗切片与特征映射...")
    vectors_np, expanded_doc_ids = vectorizer.encode_resumes(texts, doc_ids)
    
    if vectors_np is not None:
        faiss_engine.build_index(vectors_np, expanded_doc_ids)
        print(f"✅ 入库完毕！耗时: {time.time() - t_vec:.2f} 秒 (特征矩阵被切分为 {vectors_np.shape[0]} 个维度为 {vectors_np.shape[1]} 的张量块)\n")

    # ==========================================
    # 4. 交互式 JD 打捞测试
    # ==========================================
    print("="*60)
    jd_text = input("🎯 [交互检索] 请输入你要测试的岗位描述 (JD) 提示词: ").strip()
    
    if not jd_text:
        print("⚠️ 未检测到输入，将使用默认回退提示词...")
        jd_text = "寻找熟练掌握后端开发技能的程序员。"
        
    print(f"\n[阶段 3: 降维打捞] 正在 FAISS 空间中检索最匹配的片段...\n  ├─ 目标 JD: {jd_text}")
    
    # 将用户输入的 JD 坐标化
    jd_tensor = vectorizer.encode([jd_text])
    jd_vector_np = jd_tensor.cpu().numpy() if hasattr(jd_tensor, 'cpu') else jd_tensor.numpy()
    
    # 检索 Top 3
    results = faiss_engine.search(jd_vector_np, top_k=3)
    
    print("  └─ 最终排位榜单 (Max-Pooling 去重后):")
    for rank, res in enumerate(results, 1):
        print(f"     [Top {rank}] 简历 ID: {res['resume_id']} | 融合最高分: {res['score']:.4f}")

    print("="*60)

if __name__ == "__main__":
    main()