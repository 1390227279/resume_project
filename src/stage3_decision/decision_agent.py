import uvicorn
import torch
import json
import os
import yaml
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, model_validator
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.api.model_contract import (
    extract_first_json_object,
    validate_ai_evaluation_output,
    validate_parsed_resume_output,
)
from src.api.schemas import ParsedResumeSchema
from src.utils.logger import setup_logger

logger = setup_logger(name="S3_Decision", filename="s3.log")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"🚀 [Decision Agent] 正在将决策大模型载入 {ModelEngine.device} 显存...")
    model_path = os.path.join(PROJECT_ROOT, "models", ModelEngine.model_name)

    ModelEngine.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    ModelEngine.model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map=ModelEngine.device,
        trust_remote_code=True
    ).eval()

    logger.info("✅ [Decision Agent] 架构升级：已开启【大模型信息抽取(IE) + 逻辑推演】双核模式！")
    yield
    logger.info("🛑 [Decision Agent] 正在释放显存...")

app = FastAPI(title="Stage 3: Decision Agent (IE & CoT Mode)", lifespan=lifespan)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_yaml_config(file_name):
    config_path = os.path.join(PROJECT_ROOT, "configs", file_name)
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        return {}

system_config = load_yaml_config("system_config.yaml")

class ModelEngine:
    tokenizer = None
    model = None
    device = system_config.get("hardware", {}).get("device", "cuda:1")
    model_name = system_config.get("model", {}).get("name", "qwen-7b-chat")

# 🚨 契约修改：网关现在直接传原始文本过来，不再传 dict
class EvaluateRequest(BaseModel):
    jd_text: str
    resume_text: str = ""
    parsed_resume: ParsedResumeSchema | None = None

    @model_validator(mode="after")
    def require_resume_content(self):
        if self.parsed_resume is None and not self.resume_text.strip():
            raise ValueError("简历文本和结构化简历不能同时为空")
        return self

@app.post("/v1/evaluate")
async def evaluate_candidate(req: EvaluateRequest):
    # 🚨 革命性升级：让大模型同时承担【信息结构化提取】和【简历推演打分】双重任务
    system_prompt = """你是一个世界顶级的HR专家和技术面试官。
请根据提供的【岗位需求】和【候选人简历原始文本】，完成两项核心任务：
1. 信息抽取：从杂乱的简历文本中，精准提取候选人的基本信息、教育、工作经历和技能。
2. 深度评估：对比岗位需求进行多维度打分，并推演离职风险和优缺点。

严格按照如下 JSON 格式输出最终结论（绝对不能包含任何 Markdown 标记或解释废话）：
{
  "parsed_resume": {
    "basics": {"name": "真实姓名", "email": "真实邮箱", "phone": "真实电话"},
    "education": [{"institution": "大学名称", "studyType": "学历", "area": "专业"}],
    "work": [{"company": "公司名称", "position": "职位名称", "summary": "核心工作内容"}],
    "skills": [{"name": "核心技术栈", "keywords": ["技能1", "技能2"]}]
  },
  "ai_evaluation": {
    "overall_score": 85,
    "radar_dimensions": {
      "technical": 90, "experience": 80, "education": 85,
      "communication": 88, "leadership": 70, "stability": 80
    },
    "pros": ["优势1", "优势2"],
    "cons": ["风险1", "不足1"],
    "advice": "给面试官的一段核心考察建议"
  }
}
注意：必须严格输出合法且包含这两个主键的 JSON！如果简历中确实没有某项内容，请填入空字符串或空列表。"""
    
    if req.parsed_resume is not None:
        system_prompt = """你是一个严谨的 HR 专家和技术面试官。
输入已经是通过 Schema 校验的结构化简历，你只负责根据岗位需求评分，不得改写简历事实。
严格返回包含 ai_evaluation 的 JSON，分数必须是 0 至 100 的整数，不得包含 Markdown 或解释文字。
ai_evaluation 必须包含 overall_score、radar_dimensions、pros、cons、advice；
radar_dimensions 必须包含 technical、experience、education、communication、leadership、stability。"""
        structured_resume = json.dumps(
            req.parsed_resume.model_dump(),
            ensure_ascii=False,
        )
        user_prompt = (
            f"【岗位需求】\n{req.jd_text}\n\n"
            f"【结构化简历】\n{structured_resume}\n\n"
            "请只输出 ai_evaluation JSON："
        )
    else:
        user_prompt = f"【岗位需求】\n{req.jd_text}\n\n【候选人简历原始文本】\n{req.resume_text}\n\n请开始抽取与推演，并输出严格的 JSON："

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    text = ModelEngine.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = ModelEngine.tokenizer([text], return_tensors="pt").to(ModelEngine.device)
    
    try:
        # 放宽限制，让模型有充足空间写完两块数据
        generated_ids = ModelEngine.model.generate(
            model_inputs.input_ids,
            max_new_tokens=2048,  
            temperature=0.2,
            top_p=0.8
        )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = ModelEngine.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # 从模型输出中提取 JSON —— 用括号深度计数法匹配最外层 {}，稳健处理嵌套
        model_data = extract_first_json_object(response)
        if model_data is None:
            raise ValueError("无法从模型输出中定位 JSON")
        if req.parsed_resume is not None:
            evaluation_data = model_data.get("ai_evaluation", model_data)
            final_data = {
                "ai_evaluation": validate_ai_evaluation_output(evaluation_data)
            }
        else:
            final_data = {
                "parsed_resume": validate_parsed_resume_output(
                    model_data.get("parsed_resume")
                ),
                "ai_evaluation": validate_ai_evaluation_output(
                    model_data.get("ai_evaluation")
                ),
            }
        return {"code": 200, "data": final_data}
        
    except Exception as e:
        response_length = len(response) if "response" in locals() else 0
        logger.error(
            f"❌ 联合抽取失败: error_type={type(e).__name__}, "
            f"response_length={response_length}"
        )
        return {"code": 500, "msg": "模型联合提取失败"}

if __name__ == "__main__":
    port = system_config.get("server", {}).get("port", 8001)
    uvicorn.run(app, host="127.0.0.1", port=port)
