import uvicorn
import asyncio
import json
import uuid
import os
import fitz  # PyMuPDF
from PIL import Image  # 引入图像处理库，用于拼接长图
from fastapi import FastAPI, BackgroundTasks, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any

from src.utils.logger import logger
from src.utils.gpu_monitor import VRAMMonitor
from src.api.schemas import TaskSubmitRequest, CandidateData
from src.api.services.ocr_client import AIModelClient

from src.stage1_recall.extractor import PDFExtractor
from src.stage1_recall.vectorizer import ResumeVectorizer
from src.stage1_recall.faiss_engine import FAISSEngine

app = FastAPI(title="Nexus Core API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ACTIVE_TASKS: Dict[str, Dict[str, Any]] = {}
RAW_RESUME_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/raw_resumes"))
FAISS_INDEX_PATH = os.path.join(RAW_RESUME_DIR, "faiss_index.bin") 

class S1Engine:
    extractor = None
    vectorizer = None
    faiss_engine = None

@app.on_event("startup")
async def startup_event():
    logger.info("🚀 [主网关] 正在装载 Stage 1 算力防火墙...")
    S1Engine.extractor = PDFExtractor()
    S1Engine.vectorizer = ResumeVectorizer()
    S1Engine.faiss_engine = FAISSEngine(dimension=512, use_gpu=True)
    
    try:
        if hasattr(S1Engine.faiss_engine, 'load_index') and os.path.exists(FAISS_INDEX_PATH):
            S1Engine.faiss_engine.load_index(FAISS_INDEX_PATH)
            logger.info("✅ [主网关] 已成功从本地磁盘恢复历史 FAISS 向量库！")
        else:
            logger.info("ℹ️  [主网关] 底层暂未实现持久化或无历史库，使用纯内存模式。")
    except Exception as e:
        logger.error(f"❌ [主网关] 恢复 FAISS 索引失败: {e}")
        
    logger.info("✅ [主网关] 引擎就绪！")

async def pipeline_worker(task_id: str, jd_text: str, target_count: int):
    task = ACTIVE_TASKS[task_id]
    top_candidates = []
    
    try:
        # --- 漏斗 1: 极速召回 ---
        task.update({"stage": 1, "progress": 10, "msg": "FAISS 向量检索中..."})
        jd_tensor = S1Engine.vectorizer.encode([jd_text])
        jd_vector_np = jd_tensor.cpu().numpy() if hasattr(jd_tensor, 'cpu') else jd_tensor.numpy()
        search_results = S1Engine.faiss_engine.search(jd_vector_np, top_k=target_count)
        recalled_filenames = [res["resume_id"] for res in search_results]
        
        if not recalled_filenames:
            raise ValueError("FAISS 检索结果为空！请确认是否已入库简历。")
            
        task.update({"progress": 100})
        
        # --- 漏斗 2: 视觉提取 (处理多页长图) ---
        task.update({"stage": 2, "progress": 0, "msg": "DeepSeek-VL 极速 OCR 中..."})
        parsed_results = []
        for idx, filename in enumerate(recalled_filenames):
            pdf_path = os.path.join(RAW_RESUME_DIR, filename)
            img_uuid = uuid.uuid4().hex[:8]
            # 🚨 优化1：改为生成 jpg 格式，减小体积与 IO 耗时
            img_path = f"/tmp/{img_uuid}_{filename}.jpg"
            
            if os.path.exists(pdf_path):
                doc = fitz.open(pdf_path)
                images = []
                # 🚨 优化2：最多拼接 3 页，防止生成上万像素的无意义超长图撑爆显存或导致超时
                max_pages = min(len(doc), 3) 
                
                for page_num in range(max_pages):
                    # 🚨 优化3：渲染倍率降为 1.2，在保证 OCR 字迹清晰的前提下大幅削减分辨率
                    pix = doc.load_page(page_num).get_pixmap(matrix=fitz.Matrix(1.2, 1.2))
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    images.append(img)
                
                if images:
                    widths, heights = zip(*(i.size for i in images))
                    total_height = sum(heights)
                    max_width = max(widths)
                    
                    long_img = Image.new('RGB', (max_width, total_height), (255, 255, 255))
                    
                    y_offset = 0
                    for im in images:
                        long_img.paste(im, (0, y_offset))
                        y_offset += im.size[1]
                    
                    # 以 JPG 格式并带一定压缩率保存
                    long_img.save(img_path, "JPEG", quality=85)
            
            # 发送拼接好的多页长图给 S2
            raw_text = await AIModelClient.call_vision_service(img_path)
            parsed_results.append({"resume_id": filename, "raw_text": raw_text})
            
            # 阅后即焚
            if os.path.exists(img_path): os.remove(img_path)
            task.update({"progress": int(((idx + 1) / len(recalled_filenames)) * 100)})

        # --- 漏斗 3: 逻辑精排 (S3 包揽抽取与评估大权) ---
        task.update({"stage": 3, "progress": 0, "msg": "Qwen-14B 联合抽取与推演中..."})
        for idx, item in enumerate(parsed_results):
            s3_output = await AIModelClient.call_decision_service(jd_text, item["raw_text"])
            
            ai_eval = s3_output.get("ai_evaluation", {})
            parsed_res = s3_output.get("parsed_resume", {})
            
            # 防崩溃护盾：大模型输出空字符串或类型错误时的全方位清洗
            if isinstance(ai_eval, dict):
                try:
                    ai_eval["overall_score"] = int(ai_eval.get("overall_score", 60))
                except (ValueError, TypeError):
                    ai_eval["overall_score"] = 60
                
                radar = ai_eval.get("radar_dimensions", {})
                if isinstance(radar, dict):
                    dims = ["technical", "experience", "education", "communication", "leadership", "stability"]
                    for dim in dims:
                        try:
                            radar[dim] = int(radar.get(dim, 60))
                        except (ValueError, TypeError):
                            radar[dim] = 60
                    ai_eval["radar_dimensions"] = radar
                else:
                    ai_eval["radar_dimensions"] = {dim: 60 for dim in ["technical", "experience", "education", "communication", "leadership", "stability"]}
                    
            # 🚨 简历解析防崩溃护盾：强制保证 skills, education, work 是 List 类型
            if isinstance(parsed_res, dict):
                for list_field in ["skills", "education", "work"]:
                    field_val = parsed_res.get(list_field, [])
                    if isinstance(field_val, dict):
                        # 大模型把列表写成了单个对象，强行套一层列表
                        parsed_res[list_field] = [field_val]
                    elif not isinstance(field_val, list):
                        parsed_res[list_field] = []
            
            candidate = CandidateData(
                resume_id=item["resume_id"], 
                ai_evaluation=ai_eval, 
                parsed_resume=parsed_res 
            )
            top_candidates.append(candidate.model_dump())
            task.update({"progress": int(((idx + 1) / len(parsed_results)) * 100)})

        # --- 收尾 ---
        top_candidates.sort(key=lambda x: x["ai_evaluation"].get("overall_score", 0), reverse=True)
        task.update({"is_done": True, "results": top_candidates, "msg": "评估完成", "progress": 100})

    except Exception as e:
        logger.error(f"❌ [流水线异常] {e}")
        task.update({"is_done": True, "msg": f"系统异常: {e}"})
    finally:
        logger.info(f"🧹 [{task_id}] 流水线结束，触发 V100 显存清理...")
        VRAMMonitor.check_and_clean(threshold_mb=28000)

@app.post("/api/v1/task/submit")
async def submit_task(req: TaskSubmitRequest, background_tasks: BackgroundTasks):
    task_id = f"TASK_{uuid.uuid4().hex[:8].upper()}"
    ACTIVE_TASKS[task_id] = {"stage": 0, "progress": 0, "is_done": False, "results": [], "msg": "初始化"}
    background_tasks.add_task(pipeline_worker, task_id, req.jd_text, req.target_count)
    return {"code": 200, "msg": "引擎已启动", "data": {"task_id": task_id}}

@app.get("/api/v1/task/stream/{task_id}")
async def stream_task_progress(task_id: str):
    if task_id not in ACTIVE_TASKS:
        raise HTTPException(status_code=404, detail="任务不存在")

    async def event_generator():
        task = ACTIVE_TASKS[task_id]
        while not task.get("is_done", False):
            payload = {
                "stage": task.get("stage", 1),
                "progress": task.get("progress", 0),
                "msg": task.get("msg", ""),
                "pool_stats": {"survived_count": 100 if task.get("stage") > 1 else 5000},
            }
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(0.5)
        yield f"data: {json.dumps({'stage': 3, 'progress': 100, 'msg': '全部完毕'})}\n\n"
        
    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/api/v1/task/result/{task_id}")
async def get_task_result(task_id: str):
    if task_id not in ACTIVE_TASKS or not ACTIVE_TASKS[task_id]["is_done"]:
        return {"code": 400, "msg": "任务未完成"}
    return {"code": 200, "msg": "评估完成", "data": {"task_id": task_id, "top_candidates": ACTIVE_TASKS[task_id]["results"]}}

@app.post("/api/v1/database/upload")
async def upload_database(files: list[UploadFile] = File(...)):
    logger.info(f"📥 收到 {len(files)} 份简历上传请求，开始物理落盘与向量化...")
    saved_docs = []
    for file in files:
        if file.filename.lower().endswith('.pdf'):
            if not os.path.exists(RAW_RESUME_DIR):
                os.makedirs(RAW_RESUME_DIR)
            file_path = os.path.join(RAW_RESUME_DIR, file.filename)
            with open(file_path, "wb") as buffer:
                import shutil
                shutil.copyfileobj(file.file, buffer)
            saved_docs.append(file_path)
            
    if not saved_docs:
        return {"code": 400, "msg": "目前仅支持 PDF 格式"}

    texts = []
    doc_ids = []
    for pdf_path in saved_docs:
        text = S1Engine.extractor.extract_text(pdf_path)
        if text and len(text) > 20: 
            texts.append(text)
            doc_ids.append(os.path.basename(pdf_path)) 
            
    if texts:
        vector_tensor = S1Engine.vectorizer.encode(texts)
        vectors_np = vector_tensor.cpu().numpy() if hasattr(vector_tensor, 'cpu') else vector_tensor.numpy()
        S1Engine.faiss_engine.build_index(vectors_np, doc_ids)
        try:
            if hasattr(S1Engine.faiss_engine, 'save_index'):
                S1Engine.faiss_engine.save_index(FAISS_INDEX_PATH)
        except Exception as e:
            logger.error(f"❌ FAISS 落盘失败: {e}")

    return {"code": 200, "msg": "入库完成", "data": {"batch_id": "BATCH_UPLOAD", "count": len(doc_ids)}}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)