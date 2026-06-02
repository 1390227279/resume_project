#!/bin/bash
# ==========================================
# Nexus Core - 生产级引擎停止脚本
# ==========================================

stop_by_port() {
    local name=$1
    local port=$2

    if fuser $port/tcp >/dev/null 2>&1; then
        echo "🛑 正在关闭 $name (端口: $port)..."
        fuser -k $port/tcp 2>/dev/null
        sleep 1
        echo "   [成功] $name 已关闭。"
    else
        echo "ℹ️ $name 未运行 (端口 $port 无进程)。"
    fi
}

echo "🚨 准备安全关闭 Nexus Core 全链路服务..."

stop_by_port "Stage 2 视觉引擎" 8002
stop_by_port "Stage 3 决策大脑" 8001
stop_by_port "主网关 API"    8000

echo "🐳 关闭 Ollama Docker 容器..."
docker stop ollama_s2 2>/dev/null || true

echo "=========================================="
echo "✅ 所有服务已彻底清理完毕！"
echo "=========================================="
