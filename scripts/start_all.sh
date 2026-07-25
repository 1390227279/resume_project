#!/bin/bash
# ==============================================================================
# Nexus Core — 全链路微服务一键启动脚本
#
# 用法:
#   bash scripts/start_all.sh          # 生产模式（后台运行）
#   bash scripts/start_all.sh --dev    # 开发模式（前台运行 + 热重载）
# ==============================================================================

set -Eeuo pipefail
umask 077

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

PYTHON_BIN="${RESUME_PYTHON:-/root/miniconda3/envs/resume_backend/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python || true)"
fi
if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
    echo "[ERROR] 找不到可用的 Python；请先恢复 resume_backend 环境。" >&2
    exit 1
fi

LOG_DIR="logs"
PID_DIR="run"
mkdir -p "$LOG_DIR" "$PID_DIR"

NOW=$(date +"%Y%m%d_%H%M%S")

# ── 颜色输出 ──────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info()  { echo -e "${GREEN}[INFO]${NC}  $1"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC}  $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_step()  { echo -e "${BLUE}▶${NC} $1"; }

# ── 加载项目环境变量 ──────────────────────────────────────────
ENV_FILE="$PROJECT_ROOT/.env"
if [[ -f "$ENV_FILE" ]]; then
    if [[ ! -r "$ENV_FILE" ]]; then
        log_error "环境配置不可读: $ENV_FILE"
        exit 1
    fi
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
    log_info "已加载环境配置: $ENV_FILE"
else
    log_warn "未找到 $ENV_FILE，将使用代码默认值"
fi

# ── 模式判断 ──────────────────────────────────────────────
DEV_MODE=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dev)  DEV_MODE=true ;;
        --help|-h)
            echo "用法: bash scripts/start_all.sh [选项]"
            echo ""
            echo "选项:"
            echo "  --dev    开发模式：前台运行，热重载，Ctrl+C 一键停止"
            echo "  --help   显示此帮助"
            exit 0
            ;;
        *) echo "未知参数: $1，使用 --help 查看帮助。" ; exit 1 ;;
    esac
    shift
done

# ── 函数：端口预检 ────────────────────────────────────────
check_port() {
    local port=$1
    local name=$2
    local listeners
    listeners="$(ss -ltnp 2>/dev/null | grep -E "LISTEN.*:${port}([[:space:]]|$)" || true)"
    if [[ -n "$listeners" ]]; then
        log_error "$name 端口 ($port) 已被占用；为避免影响其他成员，本脚本不会结束该进程。"
        printf '%s\n' "$listeners"
        exit 1
    fi
}

check_gpu_idle() {
    local gpu_processes
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        log_error "找不到 nvidia-smi，无法安全确认 GPU 使用状态。"
        exit 1
    fi

    gpu_processes="$(
        nvidia-smi \
            --query-compute-apps=pid,process_name,used_memory \
            --format=csv,noheader 2>/dev/null || true
    )"
    if [[ -n "$gpu_processes" ]]; then
        log_error "GPU 正被其他计算进程使用；为避免影响其他成员，本脚本不会启动模型。"
        printf '%s\n' "$gpu_processes"
        exit 1
    fi
    log_info "GPU 当前无计算进程。"
}

wait_http_200() {
    local url=$1
    local name=$2
    local pid=$3
    local timeout_seconds=$4
    local elapsed=0

    while (( elapsed < timeout_seconds )); do
        if ! kill -0 "$pid" 2>/dev/null; then
            log_error "$name 启动进程已退出，请检查对应日志。"
            return 1
        fi
        if [[ "$(curl -sS -o /dev/null -w '%{http_code}' --max-time 3 "$url" 2>/dev/null || true)" == "200" ]]; then
            log_info "$name 已就绪。"
            return 0
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    log_error "$name 在 ${timeout_seconds} 秒内未就绪。"
    return 1
}

verify_system_health() {
    curl -sS --max-time 10 "http://127.0.0.1:8000/api/v1/system/health" |
        "$PYTHON_BIN" -c '
import json
import sys

body = json.load(sys.stdin)
data = body.get("data") or {}
services = data.get("services") or {}
required = {"gateway", "recall", "ocr", "decision"}
if body.get("code") != 200 or data.get("status") != "ok":
    raise SystemExit("系统健康状态不是 ok")
if set(services) != required or any(value != "up" for value in services.values()):
    raise SystemExit("服务健康状态不完整")
print("[INFO]  系统健康检查通过。")
'
}

S2_PID=""
S3_PID=""
GW_PID=""

stop_started_pid() {
    local pid=${1:-}
    [[ -n "$pid" ]] || return 0
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
}

# ── 清理函数（开发模式下 Ctrl+C 时调用）────────────────────
cleanup() {
    local saved_status=$?
    trap - EXIT INT TERM
    echo ""
    log_warn "收到中断信号，正在关闭所有服务..."
    stop_started_pid "$GW_PID"
    stop_started_pid "$S2_PID"
    stop_started_pid "$S3_PID"
    log_info "本次启动的服务已关闭。"
    exit "$saved_status"
}

if $DEV_MODE; then
    trap cleanup EXIT INT TERM
fi

# ════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════

echo ""
echo "========================================================"
echo -e "  🚀 ${BLUE}Nexus Core 全链路微服务${NC}"
echo -e "  模式: $($DEV_MODE && echo -e "${YELLOW}开发 (前台 + 热重载)${NC}" || echo -e "${GREEN}生产 (后台运行)${NC}")"
echo "========================================================"
echo ""

# ── 0. 确保 Ollama Docker 运行 ────────────────────────────
log_info "执行 GPU 预检..."
check_gpu_idle

log_step "[0/3] 检查 Ollama Docker (deepseek-ocr)..."
if docker ps --format '{{.Names}}' | grep -q 'ollama_s2'; then
    log_info "Ollama Docker 容器已在运行。"
else
    docker start ollama_s2 2>/dev/null || log_warn "找不到 ollama_s2 容器，首次使用请运行: docker run -d --name ollama_s2 -p 11434:11434 ollama/ollama"
fi
sleep 2

# ── 端口预检 ──────────────────────────────────────────────
echo ""
log_info "执行端口预检..."
check_port 8002 "Stage 2 视觉引擎"
check_port 8001 "Stage 3 决策大脑"
check_port 8000 "主网关 API"

if $DEV_MODE; then
    # ════════════════════════════════════════════════════════
    # 开发模式：前台运行，日志直打终端
    # ════════════════════════════════════════════════════════
    echo ""
    log_info "以开发模式启动，按 Ctrl+C 一键停止全部服务"
    echo ""

    S2_LOG="$LOG_DIR/s2_dev_${NOW}.log"
    S3_LOG="$LOG_DIR/s3_dev_${NOW}.log"

    log_step "[1/3] 启动 S3 决策大脑 (8001) ─ 后台"
    nohup "$PYTHON_BIN" src/stage3_decision/decision_agent.py > "$S3_LOG" 2>&1 &
    S3_PID=$!
    echo "  PID: $S3_PID | 日志: tail -f $S3_LOG"
    wait_http_200 "http://127.0.0.1:8001/openapi.json" "S3 决策大脑" "$S3_PID" 180

    log_step "[2/3] 启动 S2 视觉引擎 (8002) ─ 后台"
    nohup "$PYTHON_BIN" src/stage2_vision/vlm_server.py > "$S2_LOG" 2>&1 &
    S2_PID=$!
    echo "  PID: $S2_PID | 日志: tail -f $S2_LOG"
    wait_http_200 "http://127.0.0.1:8002/openapi.json" "S2 视觉引擎" "$S2_PID" 60

    echo ""
    echo "  ┌─────────────────────────────────────────────┐"
    echo "  │  S2 / S3 引擎已就绪，启动主网关 (8000)...  │"
    echo "  │  修改代码后 Uvicorn 会自动重载              │"
    echo "  └─────────────────────────────────────────────┘"
    echo ""

    # 主网关用 --reload 在前台运行，Ctrl+C 时 trap 会清理 S2/S3
    "$PYTHON_BIN" -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

else
    # ════════════════════════════════════════════════════════
    # 生产模式：后台 nohup，日志落盘带时间戳
    # ════════════════════════════════════════════════════════
    S2_LOG="$LOG_DIR/s2_vision_${NOW}.log"
    S3_LOG="$LOG_DIR/s3_decision_${NOW}.log"
    GW_LOG="$LOG_DIR/gateway_${NOW}.log"

    STARTUP_OK=false
    cleanup_failed_startup() {
        if ! $STARTUP_OK; then
            log_warn "启动未完成，只关闭本次脚本创建的进程。"
            stop_started_pid "$GW_PID"
            stop_started_pid "$S2_PID"
            stop_started_pid "$S3_PID"
            rm -f \
                "$PID_DIR/gateway.pid" \
                "$PID_DIR/s2_vision.pid" \
                "$PID_DIR/s3_decision.pid"
        fi
    }
    trap cleanup_failed_startup EXIT

    log_step "[1/3] 后台启动 S3 决策大脑 (8001)..."
    nohup "$PYTHON_BIN" src/stage3_decision/decision_agent.py > "$S3_LOG" 2>&1 &
    S3_PID=$!
    echo "$S3_PID" > "$PID_DIR/s3_decision.pid"
    ln -sf "$(basename "$S3_LOG")" "$LOG_DIR/s3_decision_latest.log"

    log_step "[2/3] 后台启动 S2 视觉引擎 (8002)..."
    nohup "$PYTHON_BIN" src/stage2_vision/vlm_server.py > "$S2_LOG" 2>&1 &
    S2_PID=$!
    echo "$S2_PID" > "$PID_DIR/s2_vision.pid"
    ln -sf "$(basename "$S2_LOG")" "$LOG_DIR/s2_vision_latest.log"

    log_step "[3/3] 后台启动主网关 API (8000)..."
    nohup "$PYTHON_BIN" -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 > "$GW_LOG" 2>&1 &
    GW_PID=$!
    echo "$GW_PID" > "$PID_DIR/gateway.pid"
    ln -sf "$(basename "$GW_LOG")" "$LOG_DIR/gateway_latest.log"

    wait_http_200 "http://127.0.0.1:8001/openapi.json" "S3 决策大脑" "$S3_PID" 180
    wait_http_200 "http://127.0.0.1:8002/openapi.json" "S2 视觉引擎" "$S2_PID" 60
    wait_http_200 "http://127.0.0.1:8000/api/v1/system/health" "主网关 API" "$GW_PID" 120
    verify_system_health

    STARTUP_OK=true
    trap - EXIT

    echo ""
    echo "========================================================"
    log_info "✅ 所有服务均已就绪"
    echo "========================================================"
    echo ""
    echo "  PID 记录:   ls run/"
    echo "  实时日志:"
    echo "    S3 大脑:  tail -f $LOG_DIR/s3_decision_latest.log"
    echo "    S2 视觉:  tail -f $LOG_DIR/s2_vision_latest.log"
    echo "    主网关:   tail -f $LOG_DIR/gateway_latest.log"
    echo ""
    echo "  🛑 停止服务: bash scripts/stop_engines.sh"
    echo "========================================================"
fi
