# -*- coding: utf-8 -*-
"""Historical Ollama smoke script; not used by the current backend."""
import base64
import requests
import time

# 1. 在宿主机上读取图片
image_path = "/root/resume-project/data/raw_resumes/test.jpg"

print("正在读取图片: " + image_path)
with open(image_path, "rb") as f:
    # 转成 Base64 编码发送
    img_b64 = base64.b64encode(f.read()).decode("utf-8")

# 2. 构造发给 Ollama API 的请求
url = "http://localhost:11434/api/generate"
payload = {
    "model": "deepseek-ocr",
    "prompt": "<|grounding|>Convert the document to markdown.",
    "images": [img_b64],
    "stream": False
}

print("正在将简历发送给 Stage 2 视觉大脑，请稍候 (可能需要几十秒推理)...")
start_time = time.time()

# 3. 发送请求并打印结果
try:
    response = requests.post(url, json=payload, timeout=120)
    result = response.json()
    end_time = time.time()
    print(f"\n======== 解析完成 (耗时: {end_time - start_time:.2f} 秒) ========\n")
    print(result.get("response", "解析失败，未返回内容"))
except Exception as e:
    print(f"\n请求发生错误: {e}")
