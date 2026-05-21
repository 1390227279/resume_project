#!/bin/bash
# ==============================================================================
# 多模态简历智能评估系统 - 工作区初始化脚本
# 作用：一键生成项目标准目录树与占位文件
# 运行方式：在项目根目录下执行 `bash scripts/init_workspace.sh` (假设本脚本已存在)
# 或者直接在根目录执行 `bash init_workspace.sh`
# ==============================================================================

# 开启严格模式，遇到错误立即停止
set -e

echo "🚀 开始初始化大创项目工程目录结构..."

# 1. 创建数据底座目录 (data/)
echo "📂 创建数据目录..."
mkdir -p data/raw_resumes
mkdir -p data/synthetic_benchmark
mkdir -p data/jds
mkdir -p data/vector_db

# 2. 创建模型权重仓库目录 (models/)
echo "📂 创建模型目录..."
mkdir -p models/bge-small-zh-v1.5
mkdir -p models/deepseek-vl
mkdir -p models/qwen-14b-chat

# 3. 创建全局配置中心 (configs/)
echo "📂 创建配置目录..."
mkdir -p configs
touch configs/system_config.yaml
touch configs/prompt_templates.yaml

# 4. 创建核心源代码区 (src/) 及子模块
echo "📂 创建核心源码目录 (src/)..."
# Stage 1
mkdir -p src/stage1_recall
touch src/stage1_recall/__init__.py
touch src/stage1_recall/extractor.py
touch src/stage1_recall/vectorizer.py
touch src/stage1_recall/faiss_engine.py
touch src/stage1_recall/contrastive_sft.py

# Stage 2
mkdir -p src/stage2_vision
touch src/stage2_vision/__init__.py
touch src/stage2_vision/router.py
touch src/stage2_vision/vlm_inference.py
touch src/stage2_vision/lora_sft.py

# Stage 3
mkdir -p src/stage3_decision
touch src/stage3_decision/__init__.py
touch src/stage3_decision/decision_agent.py
touch src/stage3_decision/dpo_alignment.py

# API 层
mkdir -p src/api
touch src/api/__init__.py
touch src/api/main.py
touch src/api/schemas.py

# Utils 层
mkdir -p src/utils
touch src/utils/__init__.py
touch src/utils/gpu_monitor.py
touch src/utils/logger.py

# 5. 创建自动化脚本区 (scripts/)
echo "📂 创建自动化脚本目录..."
mkdir -p scripts
touch scripts/download_models.py
touch scripts/run_pipeline.py

# 6. 创建根目录核心文件
echo "📄 创建项目根目录说明文件与依赖清单..."
touch requirements.txt
touch README.md

echo "✅ 初始化完成！您的工程骨架已搭建完毕。"
echo "请使用 'tree' 命令查看当前目录结构（如果未安装，可使用 'apt install tree' 或 'yum install tree' 安装）。"