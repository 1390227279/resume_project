# 🚀 Nexus Core - 智能简历筛选与解析系统

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![Architecture](https://img.shields.io/badge/Architecture-Dual_Core-red.svg)

Nexus Core 是一个基于多模态大模型与 RAG（检索增强生成）架构的企业级高效简历筛选系统。系统彻底摒弃了传统的正则表达式解析，首创"纯净 OCR 视觉提取 + LLM 逻辑决策"的双核解耦微服务架构，实现对复杂排版简历的无损结构化抽取与多维度智能评估。

## ✨ 核心特性

- **🧠 视逻双核解耦**: S2 (DeepSeek-VL) 作为纯粹的视网膜引擎（8002端口）专注于无损 OCR 文本提取；S3 (Qwen-7B) 作为决策大脑（8001端口）利用长上下文能力，在一个 Prompt 中同时执行深度的 JSON 结构化抽取与多维度能力推演。
- **⚡ 异步非阻塞流水线**: 基于 FastAPI 原生的 `BackgroundTasks` 搭建轻量级异步调度，配合高内聚的组件级容错，全面释放多卡 GPU 的并发算力。
- **🌊 SSE 实时流式交互**: 打通前后端流式通信管道，支持颗粒度状态实时推送（向量检索中 → 视觉 OCR 中 → 联合推演中 → 评估完成），彻底告别前端长轮询和白屏等待。
- **🛡️ 强类型清洗护盾**: 在主网关（8000端口）入库前物理植入了基于 Pydantic 的属性保底与动态类型对齐机制，死守程序底线，完美兼容大模型的输出幻觉。
- **🔍 语义级向量召回 (RAG)**: 融合 BGE-small-zh-v1.5 与 FAISS 向量数据库，通过计算职位描述 (JD) 与简历的高维特征向量余弦相似度，实现毫秒级的粗排召回漏斗。

## 🏗️ 目录结构

```text
.
├── configs/                 # 系统提示词与硬件环境配置文件
├── models/                  # 大模型权重及本地基建 (本地忽略)
├── scripts/                 # 集群一键启停、GPU监控与环境初始化脚本
└── src/                     # 核心源码
    ├── api/                 # S1 主网关路由、契约定义与微服务 Client
    ├── stage1_recall/       # 向量检索层 (BGE + FAISS 粗排召回)
    ├── stage2_vision/       # 视觉抽取层 (DeepSeek-VL 纯 OCR 引擎)
    └── stage3_decision/     # 语言逻辑层 (Qwen-7B 联合结构化与打分)

```

## 🚀 快速启动

### 环境要求

- Python 3.10+
- CUDA 11.8+ (GPU 推理)
- 16GB+ GPU 显存 (推荐 24GB)
- 8GB+ 系统内存

### 环境准备

```bash
# 创建虚拟环境
conda create -n resume_ai python=3.10
conda activate resume_ai

# 安装依赖
pip install -r requirements.txt

# 下载模型权重 (需内网访问或手动放置)
# 将 DeepSeek-VL 与 Qwen-7B 权重放入 models/ 目录