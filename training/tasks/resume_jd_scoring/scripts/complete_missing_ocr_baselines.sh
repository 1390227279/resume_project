#!/usr/bin/env bash
set -uo pipefail

ROOT=/root/resume
PY=/root/miniconda3/envs/resume_train/bin/python
TASK=$ROOT/training/tasks/resume_jd_scoring
OUT=$TASK/reports/matching_benchmark_v2/nightly_20261011_overnight_v1
COMPAT=$OUT/compat
LOGS=$OUT/logs
STATUS=$OUT/status.tsv
PADDLE_PY=$ROOT/.venvs/paddleocr_baseline/bin/python
TESS_ROOT=$ROOT/.venvs/tesseract_baseline/root
TESSERACT=$TESS_ROOT/usr/bin/tesseract
export LD_LIBRARY_PATH="$TESS_ROOT/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TESSDATA_PREFIX="$TESS_ROOT/usr/share/tesseract-ocr/4.00/tessdata"
cd "$ROOT" || exit 2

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
    return "$rc"
  fi
}

gpu1_idle() {
  local uuid busy
  uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, '$1+0==1 {gsub(/^ +| +$/,"",$2); print $2}')
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | awk -F, -v u="$uuid" '$1 ~ u {print}')
  test -z "$busy" || { echo "GPU1 occupied; refusing BGE: $busy"; return 1; }
}

test -x "$TESSERACT" || { echo "isolated tesseract missing"; exit 3; }
test -x "$PADDLE_PY" || { echo "isolated paddle python missing"; exit 4; }
"$PADDLE_PY" -c 'import numpy,cv2,paddle,paddleocr; assert numpy.__version__.startswith("1.")' || exit 5

rm -f "$OUT/tesseract_raw_text.jsonl" "$OUT/paddle_segmented_raw_text.jsonl" "$OUT/paddle_segmented_ocr_summary.json"
run_phase tesseract_ocr_retry "$PY" -u "$TASK/scripts/run_external_ocr.py" \
  --method tesseract --benchmark-root "$COMPAT" --output "$OUT/tesseract_raw_text.jsonl" \
  --lang eng --psm 3 --tesseract-cmd "$TESSERACT" || exit 10

run_phase paddle_segmented_ocr_retry "$PADDLE_PY" -u "$TASK/scripts/run_paddle_segmented_ocr.py" \
  --benchmark-root "$COMPAT" --output "$OUT/paddle_segmented_raw_text.jsonl" \
  --summary "$OUT/paddle_segmented_ocr_summary.json" --lang en --page-height 960 --overlap 96 || exit 11

run_text_route() {
  local name=$1 method=$2 external=$3
  local pred="$OUT/${name}_predictions.csv" rank="$OUT/${name}_ranking.json"
  rm -f "$pred" "$pred.meta.json" "$rank"
  if test "$method" = bge_en; then gpu1_idle || return 1; fi
  run_phase "${name}_score_retry" "$PY" -u "$TASK/scripts/run_text_baseline.py" \
    --config "$OUT/text_baseline_v2.yaml" --method "$method" --source external_jsonl \
    --external-jsonl "$external" --output "$pred" --experiment-id matching_benchmark_v2 \
    --condition "$name" || return 1
  run_phase "${name}_ranking_retry" "$PY" "$TASK/scripts/evaluate_ranking.py" \
    --predictions "$pred" --benchmark-root "$COMPAT" --output "$rank" --condition "$name"
}

run_text_route tesseract_bm25 bm25 "$OUT/tesseract_raw_text.jsonl" || exit 20
run_text_route tesseract_bge bge_en "$OUT/tesseract_raw_text.jsonl" || exit 21
run_text_route paddle_segmented_bm25 bm25 "$OUT/paddle_segmented_raw_text.jsonl" || exit 22
run_text_route paddle_segmented_bge bge_en "$OUT/paddle_segmented_raw_text.jsonl" || exit 23

run_phase final_report_complete "$PY" "$TASK/scripts/build_matching_benchmark_v2_nightly_report.py" \
  --nightly-root "$OUT" \
  --zero-summary "$ROOT/training/tasks/resume_json_extraction/runs/matching_benchmark_v2/nightly_20261011_overnight_v1_zeroshot_test300/summary.json" \
  --v3-summary "$ROOT/training/tasks/resume_json_extraction/runs/matching_benchmark_v2/nightly_20261011_overnight_v1_v3_test300/summary.json" \
  --qwen-ablation "$TASK/reports/matching_benchmark_v2/qwen_v3_2500_final/final_comparison.json" \
  --full-chain-ranking "$OUT/full_chain_qwen_ranking.json" \
  --ranking "gt_raw_bm25=$OUT/gt_raw_bm25_ranking.json" \
  --ranking "gt_raw_bge=$OUT/gt_raw_bge_ranking.json" \
  --ranking "tesseract_bm25=$OUT/tesseract_bm25_ranking.json" \
  --ranking "tesseract_bge=$OUT/tesseract_bge_ranking.json" \
  --ranking "paddle_segmented_bm25=$OUT/paddle_segmented_bm25_ranking.json" \
  --ranking "paddle_segmented_bge=$OUT/paddle_segmented_bge_ranking.json"

echo "MISSING_BASELINES_COMPLETE output=$OUT/final_report.md"
