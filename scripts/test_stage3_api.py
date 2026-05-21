import requests
import json
import time
from src.utils.logger import setup_logger

# 测试脚本的日志也统一存入 s3.log
logger = setup_logger(name="S3_API_Test", filename="s3.log")

def test_s3_evaluate_api():
    url = "http://127.0.0.1:8001/v1/evaluate"
    
    # 模拟 HR 输入的岗位需求 (JD)
    mock_jd = """
    岗位名称：资深AI后端工程师
    岗位要求：
    1. 熟练掌握 Python，精通 FastAPI 或 Django 等 Web 框架。
    2. 有实际的大模型 (LLM) 私有化部署和微调经验（熟悉 vLLM, Ollama 等）。
    3. 具备优秀的系统架构设计能力，沟通表达能力强。
    4. 能够在高压环境下带队攻坚，稳定性好。
    """
    
    # 模拟 Stage 2 (OCR 模块) 提取清洗后的候选人简历 JSON
    mock_resume = {
        "basics": {"name": "王大锤", "age": 28, "job_hopping_history": "近3年换了2家公司"},
        "education": "某985大学 计算机科学与技术 硕士",
        "skills": ["Python", "FastAPI", "PyTorch", "Docker", "Redis"],
        "work_experience": [
            {
                "company": "某头部AI独角兽",
                "role": "后端架构师",
                "description": "主导了公司内部百亿参数大模型的本地集群部署，优化了并发推理性能，将响应延迟降低了40%。"
            }
        ],
        "projects": "从零搭建了基于 FastAPI 的高并发 AI 面试官后台服务。"
    }

    payload = {
        "jd_text": mock_jd,
        "resume_json": mock_resume
    }

    logger.info("🚀 正在向 Stage 3 决策大脑发送评估请求，请稍候 (大模型正在疯狂推理)...")
    start_time = time.time()
    
    try:
        # 发送 POST 请求，设置 120 秒超时时间防断联
        response = requests.post(url, json=payload, timeout=120)
        end_time = time.time()
        
        logger.info(f"⏱️  请求完成，耗时: {end_time - start_time:.2f} 秒, 状态码: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            # 利用 dumps 格式化 JSON 字符串写入日志，便于事后排查结构
            formatted_json = json.dumps(result, indent=2, ensure_ascii=False)
            logger.info(f"🎉 [测试成功] S3 成功返回标准 JSON 数据：\n{formatted_json}")
        else:
            logger.error(f"❌ [测试失败] 服务端返回错误:\n{response.text}")
            
    except requests.exceptions.ConnectionError:
        logger.error("❌ [连接拒绝] 请检查 S3 服务是否已经启动并在 8001 端口监听！")
    except Exception as e:
        logger.error(f"❌ [其他错误] 发生了预料之外的异常: {e}")

if __name__ == "__main__":
    test_s3_evaluate_api()