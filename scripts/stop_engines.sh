#!/bin/bash
# ==========================================
# Nexus Core - 生产级引擎停止脚本 (stop.sh)
# ==========================================

PROJECT_ROOT=$(dirname $(dirname $(readlink -f $0)))
cd $PROJECT_ROOT

PID_DIR="run"
S2_PID_FILE="$PID_DIR/s2_vision.pid"
S3_PID_FILE="$PID_DIR/s3_decision.pid"

echo "🚨 准备安全关闭 Nexus Core 双引擎..."

# 优雅击杀函数
stop_service() {
    local name=$1
    local pid_file=$2

    if [ -f "$pid_file" ]; then
        local pid=$(cat "$pid_file")
        # 检查这个 PID 是否真的还活着
        if kill -0 $pid 2>/dev/null; then
            echo "🛑 正在向 $name (PID: $pid) 发送停止信号..."
            kill $pid  # 发送 SIGTERM 信号，让 Python 脚本有机会执行清理逻辑
            
            # 轮询等待进程真正死亡，防止僵尸进程
            while kill -0 $pid 2>/dev/null; do
                sleep 1
            done
            echo "   [成功] $name 已安全关闭。"
        else
            echo "⚠️ $name 的进程已不在运行，可能之前已崩溃。"
        fi
        # 进程死了，清理遗留的 PID 文件
        rm -f "$pid_file"
    else
        echo "ℹ️ $name 未运行 (找不到运行记录)。"
    fi
}

stop_service "Stage 2 视觉大脑" "$S2_PID_FILE"
stop_service "Stage 3 决策大脑" "$S3_PID_FILE"

echo "=========================================="
echo "✅ 所有相关 AI 引擎已彻底清理完毕！显存已释放。"
echo "=========================================="