# 🚀 Nexus Core — 智能简历筛选与解析系统

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![Docker](https://img.shields.io/badge/Docker-ollama-blue.svg)

Nexus Core 是一个基于大模型的智能简历筛选系统，采用 **RAG 语义召回 + 视觉 OCR + LLM 决策** 三阶段漏斗式流水线架构。

> 当前部署说明（2026-10-30）：正式系统为单卡 V3 OCR + Qwen Adapter，Stage1 在 CPU；以 [DEVELOPMENT.md](./DEVELOPMENT.md) 为准。下文旧版 Ollama、GPU FAISS 和环境准备内容为历史说明，不作为当前启动步骤。

## ✨ 核心特性

- **🧠 三阶段流水线**: S1 向量召回 (BGE + FAISS) → S2 视觉 OCR (Ollama DeepSeek-OCR) → S3 决策评估 (Qwen-7B)
- **🖼️ 条带级 OCR + 兜底**: 长图切条带发送 Ollama，OCR 失败时自动回退 PyMuPDF 按坐标精准补字
- **📐 滑动窗口分块 + Max-Pooling**: BGE 512 token 限制下，长简历重叠滑窗切片，检索时同简历多块取最高分，防止单人多块霸榜
- **⚡ 异步并行流水线**: S3 阶段 asyncio.gather 同时评估全部候选人，整体耗时 ≈ 最慢单份
- **🌊 SSE 流式推送**: 支持进度、心跳、事件编号和成功/失败终态
- **🛡️ Pydantic 类型清洗**: 入库前强制类型对齐，兼容大模型输出幻觉

## 🏗️ 架构概览

```text
HR 提交 JD
    │
    ▼
┌─────────────────────────┐
│ S1 主网关 (8000)         │  BGE-small-zh-v1.5 + FAISS GPU 索引
│                         │  向量召回 + 滑动窗口 Max-Pooling 去重
└────────┬────────────────┘
         │ Top-K 简历 ID 列表
         ▼
┌─────────────────────────┐
│ S2 视觉引擎 (8002)       │  Ollama Docker (deepseek-ocr)
│                         │  直接 JSON，非法时保留 OCR 文本
│                         │  含 PyMuPDF 精准兜底
└────────┬────────────────┘
         │ 简历纯文本
         ▼
┌─────────────────────────┐
│ S3 决策大脑 (8001)       │  Qwen2.5-7B-Instruct 本地推理
│                         │  直接路径只评分，回退路径抽取+评分
└────────┬────────────────┘
         │
         ▼
   排序结果 (SSE 推送前端)
```

## 📁 目录结构

```text
.
├── configs/                 # YAML 配置（硬件分配、Prompt 模板）
├── scripts/                 # 一键启动/停止、GPU 检测、模型下载、OCR 调试
├── src/
│   ├── api/                 # S1 主网关 (FastAPI + SSE + Pydantic)
│   ├── stage1_recall/       # 向量检索层 (BGE + FAISS + 滑动窗口)
│   ├── stage2_vision/       # 视觉 OCR 层 (Ollama Docker 调用)
│   └── stage3_decision/     # 逻辑决策层 (Qwen-7B 联合抽取+评估)
└── DEVELOPMENT.md           # 团队开发手册
```

## 🚀 快速启动

### 环境要求

- Python 3.10+
- Docker（运行 Ollama OCR 容器）
- NVIDIA GPU 16GB+ 显存（S3 Qwen-7B 本地推理）
- 16GB+ 系统内存

### 环境准备

```bash
# 1. 创建虚拟环境
conda create -n resume_backend python=3.10 -y
conda activate resume_backend

# 2. 安装依赖
pip install -r requirements.txt

# 3. 下载模型（需要网络）
python scripts/download_models.py   # BGE 向量模型 (~400MB)
python scripts/download_qwen.py     # Qwen2.5-7B (~15GB)

# 4. 启动 Ollama Docker（S2 引擎）
docker pull ollama/ollama
docker run -d --name ollama_s2 -p 11434:11434 ollama/ollama
docker exec ollama_s2 ollama pull deepseek-ocr
```

### 启动服务

```bash
# 服务器正式目录
cd /root/resume
conda activate resume_backend

# 首次部署时创建本地配置；.env 不会提交到 Git
test -f .env || install -m 600 .env.example .env

# 先确认选定 GPU 空闲、8000/8001/8002 没有冲突
nvidia-smi
ss -ltnp | grep -E ':(8000|8001|8002)\b' || true

# 正式模式（后台运行，只使用物理 GPU1；不支持 --dev）
RESUME_GPU=1 bash scripts/start_all.sh

# 查看统一健康状态
curl http://127.0.0.1:8000/api/v1/system/health

# 只停止本项目 PID 文件记录且身份匹配的进程
bash scripts/stop_engines.sh
```

启动脚本会自动加载 `.env`，在 GPU 已被占用或服务端口冲突时安全退出，并在三个服务全部通过健康检查后才报告成功。停止脚本不会按端口杀进程，也不会关闭共享的 `ollama_s2` 容器。

终端会显示资源检查、模型加载、全部就绪提示，最后输出 `SYSTEM_INTEGRATION_READY GPU=1`。加载期间请等待，不要重复执行；失败时按提示查看 `logs/s2_integrated.log`、`logs/s3_integrated.log`、`logs/gateway_integrated.log`。启动/停止不会自动开关 Windows 上的 SSH 隧道或前端。

无模型前端联调：

```bash
python -m uvicorn src.api.mock_app:app --host 127.0.0.1 --port 8000
```

固定 OpenAPI 位于 `artifacts/openapi.json`。

### 使用流程

```bash
# 1. 上传简历 PDF 入库
curl -X POST http://localhost:8000/api/v1/database/upload \
  -F "files=@/path/to/resume.pdf"

# 2. 提交评估任务
curl -X POST http://localhost:8000/api/v1/task/submit \
  -H "Content-Type: application/json" \
  -d '{"jd_text": "后端工程师，精通Python和FastAPI", "target_count": 5}'

# 3. 获取结果（替换 TASK_ID）
curl http://localhost:8000/api/v1/task/result/TASK_ID

# 可选：取消尚未结束的任务
curl -X POST http://localhost:8000/api/v1/task/TASK_ID/cancel

# 查看当前已入库简历
curl http://localhost:8000/api/v1/database/resumes

# 删除一份简历及其向量（替换 RESUME_ID）
curl -X DELETE http://localhost:8000/api/v1/database/resume/RESUME_ID
```

网关默认只允许 1 个模型任务运行、最多 10 个任务排队，并对单个任务设置
15 分钟总超时。网页会为每次使用创建临时会话：刷新会保留本次简历，不同
会话之间完全隔离，页面关闭后进入短暂宽限并清理 PDF、FAISS 向量、任务与
结果；异常断网时最多保留 30 分钟。相同会话内的相同 PDF 会按 SHA256
拒绝重复入库。

## 📊 模型清单

| 阶段 | 模型 | 部署方式 | 大小 |
|------|------|----------|------|
| S1 向量化 | BGE-small-zh-v1.5 | 本地 GPU | ~400MB |
| S2 OCR | DeepSeek-OCR | Ollama Docker | ~3GB |
| S3 决策 | Qwen2.5-7B-Instruct | 本地 GPU | ~15GB |

## 🔧 开发

详见 [DEVELOPMENT.md](./DEVELOPMENT.md)

- API 接口速查
- 日志与调试指南
- OCR 诊断工具 (`python scripts/debug_ocr.py`)
- 常见问题 (FAQ)
