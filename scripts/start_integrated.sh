#!/usr/bin/env bash
# Frozen V3 + Qwen scoring; a single physical GPU, Stage1 on CPU.
set -Eeuo pipefail
umask 077
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "启动正式V3和Qwen服务：RESUME_GPU=1 bash scripts/start_all.sh"
    exit 0
fi
if (( $# > 0 )); then echo "正式模型服务不支持该启动参数" >&2; exit 1; fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
export CUDA_VISIBLE_DEVICES="${RESUME_GPU:-1}"
export RESUME_OCR_DEVICE=cuda:0 RESUME_QWEN_DEVICE=cuda:0
export RESUME_RECALL_DEVICE=cpu RESUME_FAISS_GPU=0 TASK_TIMEOUT_SECONDS=14400
export RESUME_MAX_CONCURRENT_TASKS=1
S2_PY="${RESUME_OCR_PYTHON:-/root/miniconda3/envs/resume_train/bin/python}"
APP_PY="${RESUME_APP_PYTHON:-/root/miniconda3/envs/resume_backend/bin/python}"
echo ""
echo "🚀 准备启动 Nexus Core 全链路服务（物理 GPU $CUDA_VISIBLE_DEVICES）..."
echo "   正在检查选定 GPU、服务端口和启动锁；不会停止其他任务。"
gpu_uuid=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader)
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$gpu_uuid"; then
    echo "选定GPU已有计算任务，停止启动。" >&2; exit 1
fi
for port in 8000 8001 8002; do
    if ss -ltn | grep -Eq ":${port}[[:space:]]"; then echo "端口${port}已占用" >&2; exit 1; fi
done
mkdir -p run logs
exec 9>run/integration_start.lock
flock -n 9 || { echo "本项目已有启动流程或服务实例" >&2; exit 1; }
echo "[✓] 检查通过，正在加载 V3 视觉引擎和 Qwen 评分模型，请稍候..."
pids=()
ok=false
cleanup() {
    if ! $ok; then
        echo "[!] 启动未完成，正在回收本次启动的服务；请检查 logs/s2_integrated.log、logs/s3_integrated.log 和 logs/gateway_integrated.log。" >&2
        for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    fi
}
trap cleanup EXIT
nohup "$APP_PY" -m src.stage3_decision.decision_agent >logs/s3_integrated.log 2>&1 &
pids+=("$!"); printf '%s\n' "$!" >run/s3_decision.pid
nohup "$S2_PY" -m src.stage2_vision.vlm_server >logs/s2_integrated.log 2>&1 &
pids+=("$!"); printf '%s\n' "$!" >run/s2_vision.pid
wait_ready() {
    local url=$1 pid=$2
    for ((i=0;i<150;i++)); do
        kill -0 "$pid" 2>/dev/null || return 1
        if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    return 1
}
wait_ready http://127.0.0.1:8001/health "${pids[0]}"
wait_ready http://127.0.0.1:8002/health "${pids[1]}"
nohup "$APP_PY" -m uvicorn src.api.main:app --host "${RESUME_GATEWAY_HOST:-127.0.0.1}" --port 8000 >logs/gateway_integrated.log 2>&1 &
pids+=("$!"); printf '%s\n' "$!" >run/gateway.pid
wait_ready http://127.0.0.1:8000/api/v1/system/health "${pids[2]}"
ok=true
echo "[✓] 视觉引擎、评分模型和主网关均已通过健康检查，可以连接前端。"
echo "SYSTEM_INTEGRATION_READY GPU=$CUDA_VISIBLE_DEVICES"
