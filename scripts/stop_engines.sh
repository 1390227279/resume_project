#!/bin/bash
# ==============================================================================
# Nexus Core — 全链路服务停止脚本
#
# 用法:
#   bash scripts/stop_engines.sh          # 优雅关停 (SIGTERM)
#   bash scripts/stop_engines.sh --force  # 优雅超时后强制关停本项目进程
# ==============================================================================

set -Eeuo pipefail
umask 077

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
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
            echo "  --force, -f  优雅退出超时后，对身份匹配的本项目进程发送 SIGKILL"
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
    echo "   模式: 优雅退出超时后强制关停本项目进程"
else
    echo "   模式: 优雅关停 (SIGTERM)"
fi
echo ""

# ── 仅停止本项目 PID 文件记录且身份匹配的进程 ─────────────
stop_owned_pid() {
    local name=$1
    local pid_file=$2
    local command_marker=$3
    local pid
    local process_cwd
    local process_command
    local attempt

    if [[ ! -f "$pid_file" ]]; then
        log_warn "$name 没有 PID 记录，本脚本不会按端口结束未知进程。"
        return 0
    fi

    pid="$(tr -d '[:space:]' < "$pid_file")"
    if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
        log_warn "$name 的 PID 文件无效，已清理记录。"
        rm -f "$pid_file"
        return 0
    fi

    if ! kill -0 "$pid" 2>/dev/null; then
        log_warn "$name 的历史 PID $pid 已不存在，已清理记录。"
        rm -f "$pid_file"
        return 0
    fi

    process_cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
    process_command="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    if [[ "$process_cwd" != "$PROJECT_ROOT" || "$process_command" != *"$command_marker"* ]]; then
        log_warn "$name 的 PID $pid 不属于当前项目，保持该进程运行并清理错误记录。"
        rm -f "$pid_file"
        return 0
    fi

    kill -TERM "$pid" 2>/dev/null || true
    for attempt in {1..30}; do
        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 1
    done

    if kill -0 "$pid" 2>/dev/null; then
        if $FORCE; then
            process_cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
            process_command="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
            if [[ "$process_cwd" == "$PROJECT_ROOT" && "$process_command" == *"$command_marker"* ]]; then
                kill -KILL "$pid" 2>/dev/null || true
                log_ok "$name 已强制关闭 (PID $pid)"
            else
                log_warn "$name 的 PID 身份在等待期间发生变化，未发送 SIGKILL。"
                return 1
            fi
        else
            log_warn "$name 未在 30 秒内退出；确认身份后可使用 --force 重试。"
            return 1
        fi
    else
        log_ok "$name 已优雅关闭 (PID $pid)"
    fi

    rm -f "$pid_file"
}

STOP_FAILED=false
stop_owned_pid "主网关 API" "$PID_DIR/gateway.pid" "src.api.main:app" || STOP_FAILED=true
stop_owned_pid "Stage 2 视觉引擎" "$PID_DIR/s2_vision.pid" "src/stage2_vision/vlm_server.py" || STOP_FAILED=true
stop_owned_pid "Stage 3 决策大脑" "$PID_DIR/s3_decision.pid" "src/stage3_decision/decision_agent.py" || STOP_FAILED=true

# ── Ollama 是共享基础服务，本脚本始终保持其运行 ───────────
echo ""
if docker ps --format '{{.Names}}' | grep -q 'ollama_s2'; then
    echo "🐳 Ollama Docker 容器 (ollama_s2) 仍在运行。"
    echo "   为避免影响其他成员，停止脚本不会关闭该共享容器。"
fi

echo ""
echo "========================================================"
log_ok "✅ 已完成本项目 PID 的安全清理。"
echo "========================================================"

for port in 8000 8001 8002; do
    listeners="$(ss -ltnp 2>/dev/null | grep -E "LISTEN.*:${port}([[:space:]]|$)" || true)"
    if [[ -n "$listeners" ]]; then
        log_warn "端口 $port 仍由其他进程监听，本脚本未处理："
        printf '%s\n' "$listeners"
    fi
done

if $STOP_FAILED; then
    exit 1
fi
