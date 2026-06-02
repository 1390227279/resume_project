#!/bin/bash
# ==============================================================================
# Nexus Core — 全链路服务停止脚本
#
# 用法:
#   bash scripts/stop_engines.sh          # 优雅关停 (SIGTERM)
#   bash scripts/stop_engines.sh --force  # 强制关停 (SIGKILL)
# ==============================================================================

PROJECT_ROOT=$(dirname $(dirname $(readlink -f $0)))
cd "$PROJECT_ROOT"
PID_DIR="run"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_ok()   { echo -e "${GREEN}[✓]${NC} $1"; }
log_info() { echo -e "    $1"; }
log_warn() { echo -e "${YELLOW}[!]${NC} $1"; }

# ── 参数 ──────────────────────────────────────────────────
FORCE=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --force|-f) FORCE=true ;;
        --help|-h)
            echo "用法: bash scripts/stop_engines.sh [选项]"
            echo ""
            echo "选项:"
            echo "  --force, -f  强制关停 (SIGKILL)，不等待进程优雅退出"
            echo "  --help       显示此帮助"
            exit 0
            ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
    shift
done

echo ""
echo "🚨 准备关闭 Nexus Core 全链路服务..."
if $FORCE; then
    echo "   模式: 强制关停 (SIGKILL)"
else
    echo "   模式: 优雅关停 (SIGTERM)"
fi
echo ""

# ── 停止函数 ──────────────────────────────────────────────
stop_by_port() {
    local name=$1
    local port=$2
    local pid_file=$3

    if fuser "$port/tcp" >/dev/null 2>&1; then
        if $FORCE; then
            fuser -k -9 "$port/tcp" 2>/dev/null
            sleep 1
            log_ok "$name 已强制关闭 (端口 $port)"
        else
            # SIGTERM 优雅关停
            fuser -k "$port/tcp" 2>/dev/null
            # 等待最多 5 秒
            for _ in {1..5}; do
                if ! fuser "$port/tcp" >/dev/null 2>&1; then
                    break
                fi
                sleep 1
            done
            # 还没死就强制
            if fuser "$port/tcp" >/dev/null 2>&1; then
                log_warn "$name 未响应 SIGTERM，转为强制关闭..."
                fuser -k -9 "$port/tcp" 2>/dev/null
            fi
            log_ok "$name 已关闭 (端口 $port)"
        fi
    else
        log_warn "$name 未运行 (端口 $port 无进程)"
    fi

    # 清理 PID 文件
    if [ -n "$pid_file" ] && [ -f "$pid_file" ]; then
        rm -f "$pid_file"
    fi
}

stop_by_port "Stage 2 视觉引擎" 8002 "$PID_DIR/s2_vision.pid"
stop_by_port "Stage 3 决策大脑" 8001 "$PID_DIR/s3_decision.pid"
stop_by_port "主网关 API"     8000 "$PID_DIR/gateway.pid"

# ── Docker 容器（询问而非强制关闭）────────────────────────
echo ""
if docker ps --format '{{.Names}}' | grep -q 'ollama_s2'; then
    echo "🐳 Ollama Docker 容器 (ollama_s2) 仍在运行。"
    if $FORCE; then
        docker stop ollama_s2 2>/dev/null || true
        log_ok "Ollama Docker 已关闭。"
    else
        echo "   如需关闭请执行: docker stop ollama_s2"
        echo "   或使用 --force 参数自动关闭。"
    fi
fi

echo ""
echo "========================================================"
log_ok "✅ 所有服务已清理完毕！端口 8000 / 8001 / 8002 已释放。"
echo "========================================================"
