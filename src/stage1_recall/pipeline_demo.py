import time
import os
import torch
from extractor import PDFExtractor
from vectorizer import ResumeVectorizer

def main():
    print("="*50)
    print("🚀 Stage 1: 极速粗排全链路端到端测试 (PDF -> Text -> Vector)")
    print("="*50)

    test_pdf_path = "./data/synthetic_benchmark/strange-red-buzzard.pdf" 
    os.makedirs("data/raw_resumes", exist_ok=True)

    # ==========================================
    # 1. 引擎冷启动 (加载模型与类)
    # ==========================================
    print("\n[系统启动] 正在加载底层计算引擎...")
    t_init = time.time()
    extractor = PDFExtractor()
    # ResumeVectorizer 内部会自动接管 V100 显卡
    vectorizer = ResumeVectorizer() 
    print(f"[系统启动] 引擎加载完成，冷启动耗时: {time.time() - t_init:.2f} 秒")

    # ==========================================
    # 2. 数据准备
    # ==========================================
    if not os.path.exists(test_pdf_path):
        print(f"\n[数据准备] 正在生成极限压测用假简历: {test_pdf_path}")
        generate_dummy_pdf(test_pdf_path)

    # ==========================================
    # 3. 核心流水线：端到端吞吐测试
    # ==========================================
    print("\n[流水线执行] 开始处理文档...")
    t0 = time.time()

    # Step 3.1: 极速扒字 (CPU密集型)
    t_ext = time.time()
    raw_text = extractor.extract_text(test_pdf_path)
    ext_cost = time.time() - t_ext

    # Step 3.2: 向量提取 (GPU密集型)
    t_vec = time.time()
    # 注意：我们的模型接收的是 List[str]，因此需要把文本包在一个列表里
    vector_tensor = vectorizer.encode([raw_text])
    vec_cost = time.time() - t_vec

    total_cost = time.time() - t0

    # ==========================================
    # 4. 结果汇报
    # ==========================================
    print(f"\n✅ 简历处理流水线执行成功！单份文档总耗时: {total_cost:.4f} 秒")
    print(f"  ├─ PDF 纯文本提取耗时 (PyMuPDF): {ext_cost:.4f} 秒")
    print(f"  └─ 语义向量化耗时 (BGE + V100): {vec_cost:.4f} 秒")
    print("-" * 40)
    print(f"  ├─ 提取字符量: {len(raw_text)} chars")
    print(f"  └─ 生成张量维度: {vector_tensor.shape} (数据类型: {vector_tensor.dtype})")
    print("="*50)

if __name__ == "__main__":
    main()