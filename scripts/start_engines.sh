#!/bin/bash
# ==========================================
# Nexus Core - 生产级引擎启动脚本 (start.sh)
# ==========================================

# 1. 绝对路径定位与目录初始化
PROJECT_ROOT=$(dirname $(dirname $(readlink -f $0)))
cd $PROJECT_ROOT

LOG_DIR="logs"
PID_DIR="run"
mkdir -p $LOG_DIR $PID_DIR

# 获取当前精确到秒的时间戳
NOW=$(date +"%Y%m%d_%H%M%S")

# 定义带有时间戳的日志文件和 PID 文件路径 (⚠️ 绝对不能有空格)
S2_LOG_FILE="$LOG_DIR/s2_vision_${NOW}.log"
S3_LOG_FILE="$LOG_DIR/s3_decision_${NOW}.log"
S2_PID_FILE="$PID_DIR/s2_vision.pid"
S3_PID_FILE="$PID_DIR/s3_decision.pid"

echo "🚀 准备点燃双路 AI 引擎..."

# 2. 激活 Conda 环境
echo "🐍 正在激活 Conda 环境: resume_ai..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate resume_ai || { echo "❌ 致命错误: Conda 环境 resume_ai 激活失败！"; exit 1; }

# 3. 端口占用预检函数
check_port() {
    local port=$1
    local name=$2
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1 ; then
        echo "❌ 致命错误: $name 的端口 ($port) 已被占用！请先排查或执行 stop.sh。"
        exit 1
    fi
}

echo "🐳 确保 Ollama Docker 运行中..."
docker start ollama_s2 2>/dev/null || true
sleep 2

echo "🔍 进行环境与端口预检..."
check_port 8002 "Stage 2 视觉大脑"
check_port 8001 "Stage 3 决策大脑"

# 4. 防止重复启动
if [ -f "$S2_PID_FILE" ] && kill -0 $(cat "$S2_PID_FILE") 2>/dev/null; then
    echo "⚠️ 警告: Stage 2 已经在运行中 (PID: $(cat $S2_PID_FILE))！跳过启动。"
    exit 1
fi
if [ -f "$S3_PID_FILE" ] && kill -0 $(cat "$S3_PID_FILE") 2>/dev/null; then
    echo "⚠️ 警告: Stage 3 已经在运行中 (PID: $(cat $S3_PID_FILE))！跳过启动。"
    exit 1
fi

# 5. 拉起 Stage 2
echo "👁️ 正在后台拉起 Stage 2 (DeepSeek-VL)..."
# ⚠️ 这里加上了双引号，防止路径出问题导致 ambiguous redirect
nohup python src/stage2_vision/vlm_server.py > "$S2_LOG_FILE" 2>&1 &
S2_PID=$!
echo $S2_PID > "$S2_PID_FILE"

# 创建软链接，指向最新日志
ln -sf $(basename "$S2_LOG_FILE") $LOG_DIR/s2_vision_latest.log
echo "   [成功] S2 已挂载后台 (PID: $S2_PID)"

# 6. 拉起 Stage 3
echo "🧠 正在后台拉起 Stage 3 (Qwen-7B)..."
# ⚠️ 同样加上双引号
nohup python src/stage3_decision/qwen_server.py > "$S3_LOG_FILE" 2>&1 &
S3_PID=$!
echo $S3_PID > "$S3_PID_FILE"

# 创建软链接，指向最新日志
ln -sf $(basename "$S3_LOG_FILE") $LOG_DIR/s3_decision_latest.log
echo "   [成功] S3 已挂载后台 (PID: $S3_PID)"

# 7. 打印最终提示 (更新了 tail 命令指向 latest 软链接)
echo "=========================================="
echo "✅ 双引擎点火指令已成功发送！"
echo "💡 实时查看 S2 日志: tail -f $LOG_DIR/s2_vision_latest.log"
echo "💡 实时查看 S3 日志: tail -f $LOG_DIR/s3_decision_latest.log"
echo "🛑 安全停止引擎: bash scripts/stop.sh"
echo "=========================================="