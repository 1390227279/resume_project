#!/bin/bash
# ==============================================================================
# Nexus Core — 全链路微服务一键启动脚本
#
# 用法:
#   bash scripts/start_all.sh          # 生产模式（后台运行）
#   bash scripts/start_all.sh --dev    # 开发模式（前台运行 + 热重载）
# ==============================================================================

set -e

PROJECT_ROOT=$(dirname $(dirname $(readlink -f $0)))
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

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
FORCE_KILL=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dev)  DEV_MODE=true ;;
        --force|-f) FORCE_KILL=true ;;
        --help|-h)
            echo "用法: bash scripts/start_all.sh [选项]"
            echo ""
            echo "选项:"
            echo "  --dev    开发模式：前台运行，热重载，Ctrl+C 一键停止"
            echo "  --force  跳过端口检查，强制杀掉旧进程后启动"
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
    if lsof -Pi ":$port" -sTCP:LISTEN -t >/dev/null 2>&1; then
        if $FORCE_KILL; then
            log_warn "$name 端口 ($port) 被占用，强制清理..."
            fuser -k "$port/tcp" 2>/dev/null || true
            sleep 1
        else
            log_error "$name 端口 ($port) 已被占用！请先执行 bash scripts/stop_engines.sh"
            exit 1
        fi
    fi
}

# ── 清理函数（开发模式下 Ctrl+C 时调用）────────────────────
cleanup() {
    echo ""
    log_warn "收到中断信号，正在关闭所有服务..."
    fuser -k 8000/tcp 2>/dev/null || true
    fuser -k 8001/tcp 2>/dev/null || true
    fuser -k 8002/tcp 2>/dev/null || true
    log_info "所有端口已释放。"
    exit 0
}

if $DEV_MODE; then
    trap cleanup SIGINT SIGTERM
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
    nohup python src/stage3_decision/decision_agent.py > "$S3_LOG" 2>&1 &
    S3_PID=$!
    echo "  PID: $S3_PID | 日志: tail -f $S3_LOG"
    sleep 2

    log_step "[2/3] 启动 S2 视觉引擎 (8002) ─ 后台"
    nohup python src/stage2_vision/vlm_server.py > "$S2_LOG" 2>&1 &
    S2_PID=$!
    echo "  PID: $S2_PID | 日志: tail -f $S2_LOG"
    sleep 2

    echo ""
    echo "  ┌─────────────────────────────────────────────┐"
    echo "  │  S2 / S3 引擎已就绪，启动主网关 (8000)...  │"
    echo "  │  修改代码后 Uvicorn 会自动重载              │"
    echo "  └─────────────────────────────────────────────┘"
    echo ""

    # 主网关用 --reload 在前台运行，Ctrl+C 时 trap 会清理 S2/S3
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

else
    # ════════════════════════════════════════════════════════
    # 生产模式：后台 nohup，日志落盘带时间戳
    # ════════════════════════════════════════════════════════
    S2_LOG="$LOG_DIR/s2_vision_${NOW}.log"
    S3_LOG="$LOG_DIR/s3_decision_${NOW}.log"
    GW_LOG="$LOG_DIR/gateway_${NOW}.log"

    log_step "[1/3] 后台启动 S3 决策大脑 (8001)..."
    nohup python src/stage3_decision/decision_agent.py > "$S3_LOG" 2>&1 &
    S3_PID=$!
    echo "$S3_PID" > "$PID_DIR/s3_decision.pid"
    ln -sf "$(basename "$S3_LOG")" "$LOG_DIR/s3_decision_latest.log"

    log_step "[2/3] 后台启动 S2 视觉引擎 (8002)..."
    nohup python src/stage2_vision/vlm_server.py > "$S2_LOG" 2>&1 &
    S2_PID=$!
    echo "$S2_PID" > "$PID_DIR/s2_vision.pid"
    ln -sf "$(basename "$S2_LOG")" "$LOG_DIR/s2_vision_latest.log"

    log_step "[3/3] 后台启动主网关 API (8000)..."
    nohup uvicorn src.api.main:app --host 0.0.0.0 --port 8000 > "$GW_LOG" 2>&1 &
    GW_PID=$!
    echo "$GW_PID" > "$PID_DIR/gateway.pid"
    ln -sf "$(basename "$GW_LOG")" "$LOG_DIR/gateway_latest.log"

    echo ""
    echo "========================================================"
    log_info "✅ 所有服务已触发启动（大模型加载约需 1-2 分钟）"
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
