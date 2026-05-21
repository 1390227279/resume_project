import os
import sys
import shutil

# ====================================================
# 0. 环境变量与绝对路径保护 (必须放在最顶端)
# 彻底消灭在不同目录下运行导致的 ModuleNotFoundError
# ====================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import re
import json
import yaml
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager
from transformers import AutoModel, AutoTokenizer
from src.utils.logger import setup_logger

# ====================================================
# 0.5 基础设置与配置加载
# ====================================================
logger = setup_logger(name="S2_VisionAPI", filename="s2.log")

def load_yaml_config(file_name):
    config_path = os.path.join(PROJECT_ROOT, "configs", file_name)
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning(f"无法读取配置文件 {file_name}，将使用系统默认回退配置。报错: {e}")
        return {}

system_config = load_yaml_config("system_config.yaml")
prompt_templates = load_yaml_config("prompt_templates.yaml")

# 获取配置中的硬件设备 (默认 cuda:0)
device_config = system_config.get("hardware", {}).get("vision_device", "cuda:0")

# 1. 物理红线：强制绑定 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = device_config.split(":")[-1] if ":" in device_config else '0'

# 🚀 【核心必杀技】：强行篡改 PyTorch 的默认浮点精度
torch.set_default_dtype(torch.float16)

# ====================================================
# 1. 视觉大模型引擎单例
# ====================================================
class VisionEngine:
    tokenizer = None
    model = None

# ====================================================
# 2. 生命周期管理 (Lifespan)
# ====================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("="*50)
    logger.info(f"🚀 [S2 视觉引擎点火] 正在将多模态大模型载入 GPU-{os.environ.get('CUDA_VISIBLE_DEVICES', '0')} 显存...")
    
    model_name = system_config.get("model", {}).get("vision_name", "deepseek_vl")
    model_path = os.path.join(PROJECT_ROOT, "models", model_name)
    
    try:
        VisionEngine.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # 修复 OOM 风险：直接使用 device_map 流式加载到显存，抛弃 .cuda()
        VisionEngine.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_safetensors=True,
            device_map="cuda:0" 
        ).eval()
        
        logger.info(f"✅ [S2 视觉引擎点火] 视觉大脑已就绪！监听端口: {system_config.get('server', {}).get('vision_port', 8002)}")
        logger.info("="*50)
    except Exception as e:
        logger.error(f"❌ [S2 启动失败] 模型加载异常: {e}")
        raise e
        
    yield 
        
    logger.info("🛑 [S2 视觉引擎] 服务正在关闭清理...")

app = FastAPI(title="Stage 2: Vision Extract API (DeepSeek)", lifespan=lifespan)

class ExtractRequest(BaseModel):
    image_path: str 

# ====================================================
# 3. 核心路由与推理
# ====================================================
@app.post("/v1/extract_resume")
async def extract_resume(req: ExtractRequest):
    if not os.path.exists(req.image_path):
        logger.error(f"[拦截] 找不到物理图片文件: {req.image_path}")
        return {"code": 404, "msg": f"找不到图片文件：{req.image_path}"}

    # 读取 YAML 中的系统提示词
    stage2_prompts = prompt_templates.get("stage2_vision", {})
    base_prompt = stage2_prompts.get("system_prompt", "<image>\n你是一个专业的数据提取机器人。请严格提取图片中的简历信息。")
    
    # 1. 带有引导性中文的模板
    json_template = """
    {
      "parsed_resume": {
        "basics": { "name": "", "label": "", "email": "", "phone": ""},
        "education": [ { "institution": "", "area": "", "studyType": "", "startDate": "", "endDate": ""} ],
        "work": [ { "name": "", "position": "", "startDate": "", "endDate": "", "summary": ""} ],
        "skills": [ { "name": "", "keywords": [] } ]
      }
    }
    """
    # 🔪 使用模型原作者注释里的"官方触发咒语"，直接激活底层的纯 OCR 模式
    prompt = "<image>\nExtract the text in the image."

    try:
        logger.info(f"📥 [开始推理] 目标图片: {req.image_path}")
        junk_output = f"{req.image_path}_junk_dir"
        
        with torch.no_grad():
            response = VisionEngine.model.infer(
                VisionEngine.tokenizer, 
                prompt=prompt, 
                image_file=req.image_path,
                output_path=junk_output,  
                save_results=False        
            )
        
        # 直接拿到文本，这回应该就是纯正的简历内容了
        raw_text = str(response).replace("<｜end▁of▁sentence｜>", "").strip()
        logger.info(f"✅ [模型 OCR 提取成功] 内容片段: \n{raw_text[:300]}...")

        # 清理垃圾目录
        if os.path.exists(junk_output):
            shutil.rmtree(junk_output)

        return {"code": 200, "data": {"raw_resume_text": raw_text}}

    except Exception as e:
        logger.error(f"❌ [推理失败] 异常明细: {str(e)}")
        return {"code": 500, "msg": "视觉引擎推理失败", "raw_output": str(e)}

if __name__ == "__main__":
    port = system_config.get("server", {}).get("vision_port", 8002)
    uvicorn.run("src.stage2_vision.vlm_inference:app", host="127.0.0.1", port=port, log_level="warning")