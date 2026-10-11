#!/usr/bin/env bash
# Benchmark V2 overnight suite. GPU work is restricted to physical GPU 1.
set -uo pipefail

ROOT=/root/resume
PY=/root/miniconda3/envs/resume_train/bin/python
GPU=1
BENCHMARK="$ROOT/data/matching_benchmark_v2"
OCR_TASK="$ROOT/training/tasks/resume_json_extraction"
SCORE_TASK="$ROOT/training/tasks/resume_jd_scoring"
OCR_CONFIG="$OCR_TASK/configs/matching_benchmark_v2_ocr.yaml"
V3_ADAPTER="$OCR_TASK/outputs/v3_final/extraction_v3_3000_replay_v1_20260830_122017/checkpoint-epoch-2"
QWEN_MODEL="$ROOT/models/qwen-7b-chat"
QWEN_ADAPTER="$SCORE_TASK/runs/qwen_matching_v3_2500_continue_epoch2_v1_20261009_113224/best_adapter"
QWEN_ABLATION="$SCORE_TASK/reports/matching_benchmark_v2/qwen_v3_2500_final/final_comparison.json"
BGE_MODEL="$ROOT/models/bge-base-en-v1.5"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT="$SCORE_TASK/reports/matching_benchmark_v2/nightly_${RUN_ID}"
LOGS="$OUT/logs"
COMPAT="$OUT/compat"
mkdir -p "$LOGS"
STATUS="$OUT/status.tsv"
printf 'phase\tstatus\tstarted_at\tfinished_at\n' > "$STATUS"

exec > >(tee -a "$OUT/master.log") 2>&1
echo "NIGHTLY_START run_id=$RUN_ID output=$OUT gpu=$GPU"

gpu1_idle() {
  local uuid busy
  uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, -v n="$GPU" '$1+0==n {gsub(/^ +| +$/,"",$2); print $2}')
  test -n "$uuid" || { echo "GPU $GPU does not exist"; return 1; }
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | awk -F, -v u="$uuid" '$1 ~ u {print}')
  if test -n "$busy"; then
    echo "GPU $GPU is occupied; refusing to interfere:"
    echo "$busy"
    return 1
  fi
}

run_phase() {
  local name=$1; shift
  local began ended rc
  began=$(date -Is)
  echo "===== PHASE_START $name at $began ====="
  "$@" 2>&1 | tee "$LOGS/${name}.log"
  rc=${PIPESTATUS[0]}
  ended=$(date -Is)
  if test "$rc" -eq 0; then
    printf '%s\tOK\t%s\t%s\n' "$name" "$began" "$ended" >> "$STATUS"
    echo "===== PHASE_OK $name at $ended ====="
  else
    printf '%s\tFAILED_%s\t%s\t%s\n' "$name" "$rc" "$began" "$ended" >> "$STATUS"
    echo "===== PHASE_FAILED $name rc=$rc at $ended ====="
  fi
  return "$rc"
}

cd "$ROOT" || exit 2

# Preflight: immutable inputs, expected models, disk, and exclusive access to GPU1.
gpu1_idle || exit 3
for required in "$BENCHMARK/reports/release_manifest.json" "$OCR_CONFIG" "$V3_ADAPTER" "$QWEN_MODEL" "$QWEN_ADAPTER" "$BGE_MODEL"; do
  test -e "$required" || { echo "MISSING_REQUIRED=$required"; exit 4; }
done
df -h /root
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv

run_phase image_release_validation "$PY" \
  "$BENCHMARK/scripts/validate_and_freeze_images.py" \
  --benchmark-root "$BENCHMARK" --output "$OUT/image_release_manifest.json" || exit 5

run_phase prepare_compat "$PY" \
  "$SCORE_TASK/scripts/prepare_matching_benchmark_v2_nightly.py" compat \
  --benchmark "$BENCHMARK" --output "$COMPAT" || exit 6

cat > "$OUT/text_baseline_v2.yaml" <<EOF
benchmark_root: $COMPAT
bge_en_model: $BGE_MODEL
device: cuda:1
max_length: 512
batch_size: 8
bm25:
  k1: 1.5
  b: 0.75
tie_eps: 1.0e-6
EOF

ZERO_NAME="nightly_${RUN_ID}_zeroshot_test300"
V3_NAME="nightly_${RUN_ID}_v3_test300"
ZERO_RUN="$OCR_TASK/runs/matching_benchmark_v2/$ZERO_NAME"
V3_RUN="$OCR_TASK/runs/matching_benchmark_v2/$V3_NAME"

# Experiment 1: same 300 images, zero-shot OCR versus frozen V3 LoRA.
gpu1_idle && run_phase zero_shot_ocr "$PY" -u \
  "$OCR_TASK/scripts/evaluate_baseline.py" --config "$OCR_CONFIG" \
  --split test --limit 300 --device "$GPU" --run-name "$ZERO_NAME"

gpu1_idle && run_phase v3_lora_ocr "$PY" -u \
  "$OCR_TASK/scripts/evaluate_baseline.py" --config "$OCR_CONFIG" \
  --split test --limit 300 --device "$GPU" --adapter-dir "$V3_ADAPTER" --run-name "$V3_NAME"

# Semantic quality is reported only for outputs that are structurally available; strict rates remain separate.
if test -f "$V3_RUN/predictions.jsonl"; then
  gpu1_idle && run_phase v3_bertscore "$PY" -u \
    "$OCR_TASK/scripts/evaluate_semantic_metrics.py" --run-dir "$V3_RUN" \
    --target-jsonl "$OCR_TASK/prepared_data/matching_benchmark_v2_ocr/test.jsonl" \
    --output "$V3_RUN/semantic_metrics_bertscore.json" --metric bertscore \
    --model-type "$ROOT/models/roberta-large" --device cuda:1
fi

# Experiment 3 main route: safe repair -> short JSON retry -> image OCR text fallback -> fine-tuned Qwen.
if test -f "$V3_RUN/predictions.jsonl" && test -f "$V3_RUN/summary.json"; then
  run_phase build_v3_seed "$PY" "$SCORE_TASK/scripts/prepare_matching_benchmark_v2_nightly.py" seed \
    --benchmark "$BENCHMARK" --predictions "$V3_RUN/predictions.jsonl" --summary "$V3_RUN/summary.json" \
    --output "$OUT/v3_seed.jsonl" --output-summary "$OUT/v3_seed_summary.json"
  if test -f "$OUT/v3_seed.jsonl"; then
    gpu1_idle && run_phase complete_extraction "$PY" -u \
      "$SCORE_TASK/scripts/run_v3_complete_extraction.py" --benchmark-root "$COMPAT" \
      --config "$OCR_CONFIG" --adapter-dir "$V3_ADAPTER" \
      --seed-jsonl "$OUT/v3_seed.jsonl" --seed-summary "$OUT/v3_seed_summary.json" \
      --output-jsonl "$OUT/v3_complete_extraction.jsonl" \
      --output-summary "$OUT/v3_complete_extraction_summary.json" --device "$GPU"
  fi
fi

if test -f "$OUT/v3_complete_extraction.jsonl"; then
  gpu1_idle && run_phase full_chain_qwen "$PY" -u \
    "$SCORE_TASK/scripts/qwen_matching_benchmark_v2_eval.py" infer \
    --benchmark "$BENCHMARK" --model "$QWEN_MODEL" --adapter "$QWEN_ADAPTER" \
    --external-resumes "$OUT/v3_complete_extraction.jsonl" --device "$GPU" \
    --output "$OUT/full_chain_qwen_predictions.jsonl" --max-prompt-tokens 8192 --max-new-tokens 512
  if test -f "$OUT/full_chain_qwen_predictions.jsonl"; then
    run_phase full_chain_score "$PY" \
      "$SCORE_TASK/scripts/qwen_matching_benchmark_v2_eval.py" score \
      --benchmark "$BENCHMARK" \
      --prediction "v3_complete_chain_qwen=$OUT/full_chain_qwen_predictions.jsonl" \
      --output "$OUT/full_chain_qwen_ranking.json"
  fi
fi

# Traditional baselines. Install Tesseract into a project-local prefix; do not modify the OS.
TESS_PREFIX="$ROOT/.venvs/tesseract_baseline"
TESS_ROOT="$TESS_PREFIX/root"
TESSERACT="$TESS_ROOT/usr/bin/tesseract"
if test ! -x "$TESSERACT"; then
  mkdir -p "$TESS_PREFIX/debs" "$TESS_ROOT"
  run_phase tesseract_env_download bash -c \
    "cd '$TESS_PREFIX/debs' && apt-get download tesseract-ocr tesseract-ocr-eng libtesseract4 liblept5 && for deb in *.deb; do dpkg-deb -x \"\$deb\" '$TESS_ROOT'; done"
fi
export LD_LIBRARY_PATH="$TESS_ROOT/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TESSDATA_PREFIX="$TESS_ROOT/usr/share/tesseract-ocr/4.00/tessdata"
if test -x "$TESSERACT"; then
  run_phase tesseract_ocr "$PY" -u "$SCORE_TASK/scripts/run_external_ocr.py" \
    --method tesseract --benchmark-root "$COMPAT" --output "$OUT/tesseract_raw_text.jsonl" \
    --lang eng --psm 3 --tesseract-cmd "$TESSERACT"
else
  echo -e "tesseract_ocr\tSKIPPED_ENV_UNAVAILABLE\t$(date -Is)\t$(date -Is)" >> "$STATUS"
fi

# PaddleOCR is isolated from resume_train. Installation failure does not invalidate the other experiments.
PADDLE_VENV="$ROOT/.venvs/paddleocr_baseline"
if test ! -x "$PADDLE_VENV/bin/python"; then
  run_phase paddle_env_create "$PY" -m venv --system-site-packages "$PADDLE_VENV"
fi
if test -x "$PADDLE_VENV/bin/python" && ! "$PADDLE_VENV/bin/python" -c 'import paddleocr,paddle' >/dev/null 2>&1; then
  run_phase paddle_env_install "$PADDLE_VENV/bin/python" -m pip install \
    'PyMuPDF==1.23.8' 'pdf2docx==0.5.8' 'protobuf==4.25.3' \
    'paddlepaddle==2.6.2' 'paddleocr==2.7.3'
  # Paddle/OpenCV 4.6 are built against NumPy 1.x; newer NumPy produces an ABI error.
  run_phase paddle_numpy_compat "$PADDLE_VENV/bin/python" -m pip install --force-reinstall 'numpy==1.26.4'
fi
if test -x "$PADDLE_VENV/bin/python" && "$PADDLE_VENV/bin/python" -c 'import numpy,cv2,paddleocr,paddle; assert numpy.__version__.startswith("1.")' >/dev/null 2>&1; then
  run_phase paddle_segmented_ocr "$PADDLE_VENV/bin/python" -u \
    "$SCORE_TASK/scripts/run_paddle_segmented_ocr.py" --benchmark-root "$COMPAT" \
    --output "$OUT/paddle_segmented_raw_text.jsonl" \
    --summary "$OUT/paddle_segmented_ocr_summary.json" --lang en --page-height 960 --overlap 96
else
  echo -e "paddle_segmented_ocr\tSKIPPED_ENV_UNAVAILABLE\t$(date -Is)\t$(date -Is)" >> "$STATUS"
fi

run_text_route() {
  local name=$1 method=$2 source=$3 external=${4:-}
  local prediction="$OUT/${name}_predictions.csv"
  local ranking="$OUT/${name}_ranking.json"
  local args=("$PY" -u "$SCORE_TASK/scripts/run_text_baseline.py" --config "$OUT/text_baseline_v2.yaml"
    --method "$method" --source "$source" --output "$prediction"
    --experiment-id matching_benchmark_v2 --condition "$name")
  if test -n "$external"; then args+=(--external-jsonl "$external"); fi
  if test "$method" = bge_en; then
    gpu1_idle || return 1
  fi
  run_phase "${name}_score" "${args[@]}" || return 1
  run_phase "${name}_ranking" "$PY" "$SCORE_TASK/scripts/evaluate_ranking.py" \
    --predictions "$prediction" --benchmark-root "$COMPAT" --output "$ranking" --condition "$name"
}

run_text_route gt_raw_bm25 bm25 gt_raw_text
run_text_route gt_raw_bge bge_en gt_raw_text
if test -f "$OUT/tesseract_raw_text.jsonl"; then
  run_text_route tesseract_bm25 bm25 external_jsonl "$OUT/tesseract_raw_text.jsonl"
  run_text_route tesseract_bge bge_en external_jsonl "$OUT/tesseract_raw_text.jsonl"
fi
if test -f "$OUT/paddle_segmented_raw_text.jsonl"; then
  run_text_route paddle_segmented_bm25 bm25 external_jsonl "$OUT/paddle_segmented_raw_text.jsonl"
  run_text_route paddle_segmented_bge bge_en external_jsonl "$OUT/paddle_segmented_raw_text.jsonl"
fi

REPORT_ARGS=("$PY" "$SCORE_TASK/scripts/build_matching_benchmark_v2_nightly_report.py"
  --nightly-root "$OUT" --zero-summary "$ZERO_RUN/summary.json" --v3-summary "$V3_RUN/summary.json"
  --qwen-ablation "$QWEN_ABLATION" --full-chain-ranking "$OUT/full_chain_qwen_ranking.json")
for name in gt_raw_bm25 gt_raw_bge tesseract_bm25 tesseract_bge paddle_segmented_bm25 paddle_segmented_bge; do
  REPORT_ARGS+=(--ranking "$name=$OUT/${name}_ranking.json")
done
run_phase final_report "${REPORT_ARGS[@]}"

echo "NIGHTLY_DONE run_id=$RUN_ID output=$OUT"
echo "STATUS_FILE=$STATUS"
echo "FINAL_REPORT=$OUT/final_report.md"
