import uvicorn
import torch
import json
import os
import yaml
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, model_validator
from src.api.model_contract import (
    extract_first_json_object,
    normalize_qwen_fallback_output,
    validate_ai_evaluation_output,
)
from src.api.schemas import ParsedResumeSchema
from src.utils.logger import setup_logger

logger = setup_logger(name="S3_Decision", filename="s3.log")

@asynccontextmanager
async def lifespan(app: FastAPI):
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    ModelEngine.model = None
    ModelEngine.tokenizer = None
    torch.cuda.empty_cache()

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


def configured_positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


QWEN_MAX_INPUT_TOKENS = configured_positive_int(
    "RESUME_QWEN_MAX_INPUT_TOKENS",
    6144,
)

class ModelEngine:
    tokenizer = None
    model = None
    device = system_config.get("hardware", {}).get("device", "cuda:1")
    model_name = system_config.get("model", {}).get("name", "qwen-7b-chat")


FALLBACK_SYSTEM_PROMPT = """你是一个严谨的 HR 专家和技术面试官。
输入是可能包含 OCR 噪声、断行或识别错误的简历原始文本。请只依据其中可见事实，
根据岗位需求同时完成信息抽取与匹配评估，不要因为格式噪声自行补写不存在的经历。
只返回一个合法 JSON 对象，不得返回 Markdown、解释、思维过程或额外字段。
字段名称必须严格保持如下形式，禁止将 work.name 改成 company：
{
  "parsed_resume": {
    "basics": {"name": "", "label": "", "email": "", "phone": ""},
    "education": [{"institution": "", "area": "", "studyType": "", "startDate": "", "endDate": ""}],
    "work": [{"name": "", "position": "", "startDate": "", "endDate": "", "summary": ""}],
    "skills": [{"name": "", "keywords": []}]
  },
  "ai_evaluation": {
    "overall_score": 0,
    "radar_dimensions": {
      "technical": 0, "experience": 0, "education": 0,
      "communication": 0, "leadership": 0, "stability": 0
    },
    "pros": [], "cons": [], "advice": ""
  }
}
所有分数必须是 0 至 100 的整数。缺失事实使用空字符串或空数组，禁止猜测。"""

STRUCTURED_SYSTEM_PROMPT = """你是一个严谨的 HR 专家和技术面试官。
输入已经是通过 Schema 校验的结构化简历，你只负责根据岗位需求评分，不得改写简历事实。
只返回一个合法 JSON 对象，不得返回 Markdown、解释或思维过程：
{
  "ai_evaluation": {
    "overall_score": 0,
    "radar_dimensions": {
      "technical": 0, "experience": 0, "education": 0,
      "communication": 0, "leadership": 0, "stability": 0
    },
    "pros": [], "cons": [], "advice": ""
  }
}
所有分数必须是 0 至 100 的整数。"""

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


def build_evaluation_prompts(req: EvaluateRequest) -> tuple[str, str]:
    if req.parsed_resume is not None:
        structured_resume = json.dumps(
            req.parsed_resume.model_dump(),
            ensure_ascii=False,
        )
        user_prompt = (
            f"【岗位需求】\n{req.jd_text}\n\n"
            f"【结构化简历】\n{structured_resume}\n\n"
            "请只输出规定的 ai_evaluation JSON。"
        )
        return STRUCTURED_SYSTEM_PROMPT, user_prompt

    user_prompt = (
        f"【岗位需求】\n{req.jd_text}\n\n"
        f"【候选人简历原始文本】\n{req.resume_text}\n\n"
        "请只输出规定的 parsed_resume 与 ai_evaluation JSON。"
    )
    return FALLBACK_SYSTEM_PROMPT, user_prompt


def prepare_model_inputs(
    tokenizer,
    text: str,
    device: str,
    max_input_tokens: int = QWEN_MAX_INPUT_TOKENS,
):
    model_inputs = tokenizer([text], return_tensors="pt")
    original_tokens = int(model_inputs.input_ids.shape[-1])
    if original_tokens > max_input_tokens:
        head_tokens = max_input_tokens * 3 // 4
        tail_tokens = max_input_tokens - head_tokens
        for key in ("input_ids", "attention_mask"):
            value = model_inputs[key]
            model_inputs[key] = torch.cat(
                (value[:, :head_tokens], value[:, -tail_tokens:]),
                dim=1,
            )
        logger.warning(
            "[Decision Agent] 输入已按安全预算截断: "
            f"original_tokens={original_tokens}, kept_tokens={max_input_tokens}"
        )
    return model_inputs.to(device)


def parse_model_response(response: str, req: EvaluateRequest) -> dict:
    model_data = extract_first_json_object(response)
    if model_data is None:
        raise ValueError("json_not_found")
    if req.parsed_resume is not None:
        evaluation_data = model_data.get("ai_evaluation", model_data)
        return {
            "ai_evaluation": validate_ai_evaluation_output(evaluation_data)
        }
    return normalize_qwen_fallback_output(model_data)


def generate_model_response(messages: list[dict[str, str]]) -> str:
    text = ModelEngine.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs = prepare_model_inputs(
        ModelEngine.tokenizer,
        text,
        ModelEngine.device,
    )
    with torch.inference_mode():
        generated = ModelEngine.model.generate(
            model_inputs.input_ids,
            attention_mask=model_inputs.attention_mask,
            max_new_tokens=1536,
            do_sample=False,
            pad_token_id=ModelEngine.tokenizer.eos_token_id,
        )
    generated = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated)
    ]
    return ModelEngine.tokenizer.batch_decode(
        generated,
        skip_special_tokens=True,
    )[0]


def build_repair_messages(
    messages: list[dict[str, str]],
    invalid_response: str,
) -> list[dict[str, str]]:
    return [
        *messages,
        {"role": "assistant", "content": invalid_response},
        {
            "role": "user",
            "content": (
                "上一版输出不符合指定 JSON 契约。请保留已提取的事实和评分，"
                "补齐缺失字段并修复 JSON 语法。只输出一个合法 JSON 对象，"
                "不要输出 Markdown 或解释。"
            ),
        },
    ]


def safe_contract_reason(error: Exception) -> str:
    if type(error) is ValueError:
        return str(error)
    return type(error).__name__

@app.post("/v1/evaluate")
async def evaluate_candidate(req: EvaluateRequest):
    system_prompt, user_prompt = build_evaluation_prompts(req)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    try:
        response = generate_model_response(messages)
        try:
            final_data = parse_model_response(response, req)
        except ValueError as first_error:
            logger.warning(
                "[Decision Agent] 首次 JSON 契约校验失败，执行一次修复重试: "
                f"reason={safe_contract_reason(first_error)}"
            )
            torch.cuda.empty_cache()
            response = generate_model_response(
                build_repair_messages(messages, response)
            )
            final_data = parse_model_response(response, req)
        return {"code": 200, "data": final_data}
        
    except Exception as e:
        response_length = len(response) if "response" in locals() else 0
        logger.error(
            f"❌ 联合抽取失败: error_type={type(e).__name__}, "
            f"response_length={response_length}, "
            f"reason={safe_contract_reason(e)}"
        )
        return {"code": 500, "msg": "模型联合提取失败"}

if __name__ == "__main__":
    port = system_config.get("server", {}).get("port", 8001)
    uvicorn.run(app, host="127.0.0.1", port=port)
