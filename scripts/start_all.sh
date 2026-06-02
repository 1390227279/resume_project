#!/bin/bash

# ==============================================================================
# 简历筛选系统：一键启动微服务集群
# ==============================================================================

# 强制切换到项目根目录，防止在 scripts/ 下运行时路径错乱
PROJECT_ROOT=$(dirname $(dirname $(readlink -f $0)))
cd $PROJECT_ROOT

export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH

# 1. 确保日志目录存在
mkdir -p logs

# ==============================================================================
# 定义 Bash 版本的日志函数，将输出同步追加到 logs/system.log，贯彻工程规范
# ==============================================================================
LOG_FILE="logs/system.log"

log_info() {
    # 打印到终端的同时，使用 tee 追加到日志文件
    echo "$(date '+%Y-%m-%d %H:%M:%S') - [INFO] - STARTUP_SCRIPT - $1" | tee -a "$LOG_FILE"
}

log_error() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') - [ERROR] - STARTUP_SCRIPT - $1" | tee -a "$LOG_FILE"
}

log_info "🚀 开始启动 AI 简历筛选全链路微服务集群..."

# 2. 杀死可能残留的旧进程 (根据端口号)
log_info "🧹 清理残留的端口进程 (8000, 8001, 8002)..."
fuser -k -9 8000/tcp 2>/dev/null
fuser -k -9 8001/tcp 2>/dev/null
fuser -k -9 8002/tcp 2>/dev/null
sleep 2

# 2.5 确保 Ollama Docker 运行
log_info "🐳 [0/3] 检查并启动 Ollama Docker (deepseek-ocr)..."
docker start ollama_s2 2>/dev/null || true
sleep 2

# 3. 启动 S3 决策大脑 (监听 8001 端口, 占用 GPU-1)
log_info "🧠 [1/3] 正在后台启动 S3 决策大脑..."
nohup python src/stage3_decision/decision_agent.py > logs/s3_server.log 2>&1 &

# 4. 启动 S2 视觉引擎 (监听 8002 端口, 占用 GPU-0)
log_info "👁️ [2/3] 正在后台启动 S2 视觉引擎..."
nohup python src/stage2_vision/vlm_server.py > logs/s2_server.log 2>&1 &

# 5. 启动主网关 API (监听 8000 端口)
# 修复：主网关文件位于 src 目录下，使用 src.main:app 启动
log_info "🌐 [3/3] 正在后台启动主网关 API..."
nohup uvicorn src.api.main:app --host 0.0.0.0 --port 8000 > logs/gateway.log 2>&1 &

log_info "==================================================================="
log_info "✅ 所有服务已成功在后台触发启动！(大模型加载进显存大约需要 1-2 分钟)"
log_info "==================================================================="
log_info "👉 您可以使用以下命令实时查看大模型加载进度："
log_info "   系统全局日志: tail -f logs/system.log"
log_info "   S3 大脑日志:  tail -f logs/s3_server.log"
log_info "   S2 视觉日志:  tail -f logs/s2_server.log"
log_info "   主网关 日志:  tail -f logs/gateway.log"
log_info "==================================================================="