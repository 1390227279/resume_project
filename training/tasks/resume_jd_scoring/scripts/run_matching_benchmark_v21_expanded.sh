#!/usr/bin/env bash
# Benchmark V2.1 one-click suite: reuse Core300, infer only New200, report Expanded500.
# All GPU phases are restricted to physical GPU 1.  This file is not auto-started.
set -Eeuo pipefail

ROOT=/root/resume
PY=/root/miniconda3/envs/resume_train/bin/python
GPU=1
CORE="$ROOT/data/matching_benchmark_v2"
V21="$ROOT/data/matching_benchmark_v2_1"
OCR_TASK="$ROOT/training/tasks/resume_json_extraction"
SCORE_TASK="$ROOT/training/tasks/resume_jd_scoring"
OCR_TEMPLATE="$OCR_TASK/configs/matching_benchmark_v2_ocr.yaml"
V3_ADAPTER="$OCR_TASK/outputs/v3_final/extraction_v3_3000_replay_v1_20260830_122017/checkpoint-epoch-2"
QWEN_MODEL="$ROOT/models/qwen-7b-chat"
QWEN_ADAPTER="$SCORE_TASK/runs/qwen_matching_v3_2500_continue_epoch2_v1_20261009_113224/best_adapter"
BGE_MODEL="$ROOT/models/bge-base-en-v1.5"
ROBERTA_MODEL="$ROOT/models/roberta-large"
HELPER="$SCORE_TASK/scripts/prepare_matching_benchmark_v21_expanded.py"
QWEN_EVAL="$SCORE_TASK/scripts/qwen_matching_benchmark_v21_eval.py"

# A stable RUN_ID makes every phase resumable after logout or interruption.
RUN_ID="${RUN_ID:-expanded500_v1}"
OUT="$SCORE_TASK/reports/matching_benchmark_v2_1/$RUN_ID"
LOGS="$OUT/logs"
DONE="$OUT/.done"
RUNTIME="$OUT/runtime"
OCR_RUNS="$OCR_TASK/runs/matching_benchmark_v2_1/$RUN_ID"
STATUS="$OUT/status.tsv"

CORE_NIGHTLY="$SCORE_TASK/reports/matching_benchmark_v2/nightly_20261011_overnight_v1"
CORE_QWEN="$SCORE_TASK/reports/matching_benchmark_v2/qwen_v3_2500_final"
CORE_RAW_QWEN="$SCORE_TASK/reports/matching_benchmark_v2/qwen_input_ablation_v1"
CORE_FULL_BASE="$SCORE_TASK/reports/matching_benchmark_v2/v3_base_qwen_control_v1/base_qwen_predictions.jsonl"
NEW_QWEN="$SCORE_TASK/reports/matching_benchmark_v2_1/new200_base_adapter_v1"
CORE_ZERO_RUN="$OCR_TASK/runs/matching_benchmark_v2/nightly_20261011_overnight_v1_zeroshot_test300"
CORE_V3_RUN="$OCR_TASK/runs/matching_benchmark_v2/nightly_20261011_overnight_v1_v3_test300"

ZERO_NAME="${RUN_ID}_zeroshot_expanded500"
V3_NAME="${RUN_ID}_v3_expanded500"
ZERO_RUN="$OCR_RUNS/$ZERO_NAME"
V3_RUN="$OCR_RUNS/$V3_NAME"

usage() {
  cat <<'EOF'
Usage:
  bash run_matching_benchmark_v21_expanded.sh --self-test   # static checks only
  bash run_matching_benchmark_v21_expanded.sh --preflight  # input/GPU checks only
  bash run_matching_benchmark_v21_expanded.sh              # execute/resume all phases

Optional: RUN_ID=my_name bash ...
The suite refuses to start a GPU phase while physical GPU 1 is occupied.
EOF
}

gpu1_idle() {
  local uuid busy
  uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, -v n="$GPU" '$1+0==n {gsub(/^ +| +$/,"",$2); print $2}')
  test -n "$uuid" || { echo "GPU $GPU does not exist"; return 1; }
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | awk -F, -v u="$uuid" '$1 ~ u {print}')
  if test -n "$busy"; then
    echo "Physical GPU $GPU is occupied. Refusing to interfere with another task:"
    echo "$busy"
    return 1
  fi
}

require_path() {
  test -e "$1" || { echo "MISSING_REQUIRED=$1"; return 1; }
}

static_self_test() {
  "$PY" -m py_compile "$HELPER" "$QWEN_EVAL"
  "$PY" "$HELPER" --help >/dev/null
  "$PY" "$QWEN_EVAL" --help >/dev/null
  bash -n "$0"
  test "$GPU" = 1
  if grep -nE -- '--device[ =]+0|cuda:0' "$0" | grep -v 'grep -nE'; then
    echo "GPU0 reference found in orchestration script"
    return 1
  fi
  echo "BENCHMARK_V21_SCRIPT_SELF_TEST_OK"
}

preflight() {
  local required
  for required in \
    "$PY" "$HELPER" "$QWEN_EVAL" "$OCR_TEMPLATE" "$V3_ADAPTER" \
    "$QWEN_MODEL" "$QWEN_ADAPTER" "$BGE_MODEL" "$ROBERTA_MODEL" \
    "$CORE/public_inputs/pairs.jsonl" "$CORE/labels_private/pair_labels.jsonl" \
    "$V21/public_inputs/new_boundary_pairs.jsonl" "$V21/labels_private/new_boundary_labels.jsonl" \
    "$CORE/assets/resumes/images/BENCHV2_R_0001.png" \
    "$V21/assets/resumes/images/BENCHV2_R_0301.png" \
    "$CORE_ZERO_RUN/predictions.jsonl" "$CORE_V3_RUN/predictions.jsonl" \
    "$CORE_QWEN/base_predictions.jsonl" "$CORE_QWEN/adapter_predictions.jsonl" \
    "$CORE_RAW_QWEN/base_raw_text_predictions.jsonl" "$CORE_RAW_QWEN/adapter_raw_text_predictions.jsonl" \
    "$CORE_FULL_BASE" "$CORE_NIGHTLY/full_chain_qwen_predictions.jsonl" \
    "$CORE_NIGHTLY/tesseract_raw_text.jsonl" "$CORE_NIGHTLY/paddle_segmented_raw_text.jsonl" \
    "$NEW_QWEN/base_predictions.jsonl" "$NEW_QWEN/adapter_predictions.jsonl"; do
    require_path "$required" || return 1
  done
  local new_images new_raw new_json
  new_images=$(find "$V21/assets/resumes/images" -maxdepth 1 -type f -name '*.png' | wc -l)
  new_raw=$(find "$V21/assets/resumes/raw_text" -maxdepth 1 -type f -name '*.txt' | wc -l)
  new_json=$(find "$V21/assets/resumes/gt_json" -maxdepth 1 -type f -name '*.json' | wc -l)
  test "$new_images" -eq 200 && test "$new_raw" -eq 200 && test "$new_json" -eq 200 || {
    echo "V2.1 assets incomplete: images=$new_images raw_text=$new_raw gt_json=$new_json"
    return 1
  }
  gpu1_idle
  df -h /root
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
  echo "BENCHMARK_V21_PREFLIGHT_OK"
}

run_phase() {
  local name=$1; shift
  local marker="$DONE/$name.ok" began ended rc
  if test -f "$marker"; then
    echo "===== PHASE_SKIP $name (already complete) ====="
    return 0
  fi
  began=$(date -Is)
  echo "===== PHASE_START $name at $began ====="
  set +e
  "$@" 2>&1 | tee "$LOGS/$name.log"
  rc=${PIPESTATUS[0]}
  set -e
  ended=$(date -Is)
  if test "$rc" -ne 0; then
    printf '%s\tFAILED_%s\t%s\t%s\n' "$name" "$rc" "$began" "$ended" >> "$STATUS"
    echo "===== PHASE_FAILED $name rc=$rc at $ended ====="
    return "$rc"
  fi
  touch "$marker"
  printf '%s\tOK\t%s\t%s\n' "$name" "$began" "$ended" >> "$STATUS"
  echo "===== PHASE_OK $name at $ended ====="
}

gpu_phase() {
  local name=$1; shift
  gpu1_idle || return 1
  run_phase "$name" "$@"
}

seed_if_missing() {
  local source=$1 target=$2
  if test ! -f "$target"; then
    mkdir -p "$(dirname "$target")"
    cp -- "$source" "$target"
  fi
}

merge_jsonl() {
  "$PY" "$HELPER" merge --left "$1" --right "$2" --output "$3" --key "$4" --expected "$5"
}

qwen_infer() {
  local name=$1 output=$2 external=$3 adapter=${4:-}
  local args=("$PY" -u "$QWEN_EVAL" infer --benchmark "$V21" --scope expanded500
    --model "$QWEN_MODEL" --device "$GPU" --output "$output"
    --max-prompt-tokens 8192 --max-new-tokens 512)
  test -n "$external" && args+=(--external-resumes "$external")
  test -n "$adapter" && args+=(--adapter "$adapter")
  gpu_phase "$name" "${args[@]}"
}

qwen_score_pair() {
  local name=$1 base_predictions=$2 adapter_predictions=$3 output=$4
  run_phase "$name" "$PY" "$QWEN_EVAL" score --benchmark "$V21" --scope expanded500 \
    --prediction "base=$base_predictions" --prediction "lora=$adapter_predictions" --output "$output"
}

run_text_route() {
  local name=$1 method=$2 source=$3 external=${4:-}
  local predictions="$OUT/traditional/${name}_predictions.csv"
  local ranking="$OUT/traditional/${name}_ranking.json"
  local args=("$PY" -u "$SCORE_TASK/scripts/run_text_baseline.py" --config "$RUNTIME/text_baseline_expanded500.yaml"
    --method "$method" --source "$source" --output "$predictions"
    --experiment-id matching_benchmark_v2_1_expanded500 --condition "$name")
  test -n "$external" && args+=(--external-jsonl "$external")
  if test "$method" = bge_en; then
    gpu_phase "${name}_score" "${args[@]}"
  else
    run_phase "${name}_score" "${args[@]}"
  fi
  run_phase "${name}_ranking" "$PY" "$SCORE_TASK/scripts/evaluate_ranking.py" \
    --predictions "$predictions" --benchmark-root "$RUNTIME/compat_expanded500" \
    --output "$ranking" --condition "$name"
}

case "${1:-}" in
  --help|-h) usage; exit 0 ;;
  --self-test) static_self_test; exit $? ;;
  --preflight) static_self_test; preflight; exit $? ;;
  "") ;;
  *) usage; exit 2 ;;
esac

mkdir -p "$LOGS" "$DONE" "$RUNTIME" "$OCR_RUNS" "$OUT/traditional" "$OUT/qwen"
if test ! -f "$STATUS"; then
  printf 'phase\tstatus\tstarted_at\tfinished_at\n' > "$STATUS"
fi
exec 9>"/tmp/resume_benchmark_v21_gpu1.lock"
flock -n 9 || { echo "Another Benchmark V2.1 suite owns the lock"; exit 3; }
exec > >(tee -a "$OUT/master.log") 2>&1
cd "$ROOT"
echo "BENCHMARK_V21_START run_id=$RUN_ID output=$OUT physical_gpu=$GPU"
static_self_test
preflight

run_phase prepare_expanded500 "$PY" "$HELPER" prepare \
  --core "$CORE" --new "$V21" --output "$RUNTIME" \
  --ocr-config "$OCR_TEMPLATE" --ocr-runs "$OCR_RUNS"

cat > "$RUNTIME/text_baseline_expanded500.yaml" <<EOF
benchmark_root: $RUNTIME/compat_expanded500
bge_en_model: $BGE_MODEL
device: cuda:1
max_length: 512
batch_size: 8
bm25:
  k1: 1.5
  b: 0.75
tie_eps: 1.0e-6
EOF

# Experiment 1: zero-shot OCR versus frozen V3 LoRA on the same Expanded500 images.
# The first 300 rows are copied from the immutable Core300 run; evaluator resumes New200.
seed_if_missing "$CORE_ZERO_RUN/predictions.jsonl" "$ZERO_RUN/predictions.jsonl"
seed_if_missing "$CORE_V3_RUN/predictions.jsonl" "$V3_RUN/predictions.jsonl"
gpu_phase zero_shot_ocr_new200 "$PY" -u "$OCR_TASK/scripts/evaluate_baseline.py" \
  --config "$RUNTIME/ocr_expanded500.yaml" --split test --limit 500 --device "$GPU" --run-name "$ZERO_NAME"
gpu_phase v3_lora_ocr_new200 "$PY" -u "$OCR_TASK/scripts/evaluate_baseline.py" \
  --config "$RUNTIME/ocr_expanded500.yaml" --split test --limit 500 --device "$GPU" \
  --adapter-dir "$V3_ADAPTER" --run-name "$V3_NAME"
gpu_phase v3_expanded500_bertscore "$PY" -u "$OCR_TASK/scripts/evaluate_semantic_metrics.py" \
  --run-dir "$V3_RUN" --target-jsonl "$RUNTIME/prepared_ocr/test.jsonl" \
  --output "$V3_RUN/semantic_metrics_bertscore.json" --metric bertscore \
  --model-type "$ROBERTA_MODEL" --device cuda:1

# Build the single official recovery route: suffix repair -> safe normalization ->
# short JSON retry -> OCR text fallback. It never reads GT as model input.
run_phase build_v3_expanded_seed "$PY" "$HELPER" seed \
  --predictions "$V3_RUN/predictions.jsonl" --summary "$V3_RUN/summary.json" \
  --compat "$RUNTIME/compat_expanded500" --expected 500 \
  --output "$OUT/v3_expanded_seed.jsonl" --output-summary "$OUT/v3_expanded_seed_summary.json"
gpu_phase v3_complete_recovery "$PY" -u "$SCORE_TASK/scripts/run_v3_complete_extraction.py" \
  --benchmark-root "$RUNTIME/compat_expanded500" --config "$RUNTIME/ocr_expanded500.yaml" \
  --adapter-dir "$V3_ADAPTER" --seed-jsonl "$OUT/v3_expanded_seed.jsonl" \
  --seed-summary "$OUT/v3_expanded_seed_summary.json" \
  --output-jsonl "$OUT/v3_complete_extraction.jsonl" \
  --output-summary "$OUT/v3_complete_extraction_summary.json" --device "$GPU"

# Experiment 2: the 2x2 Qwen input/fine-tuning ablation.
# GT-JSON predictions already exist for both Core300 and New200, so only merge and score.
run_phase merge_gt_json_base merge_jsonl \
  "$CORE_QWEN/base_predictions.jsonl" "$NEW_QWEN/base_predictions.jsonl" \
  "$OUT/qwen/gt_json_base_predictions.jsonl" pair_id 500
run_phase merge_gt_json_lora merge_jsonl \
  "$CORE_QWEN/adapter_predictions.jsonl" "$NEW_QWEN/adapter_predictions.jsonl" \
  "$OUT/qwen/gt_json_lora_predictions.jsonl" pair_id 500
qwen_score_pair score_gt_json_2x2 "$OUT/qwen/gt_json_base_predictions.jsonl" \
  "$OUT/qwen/gt_json_lora_predictions.jsonl" "$OUT/qwen/gt_json_base_vs_lora.json"

# Raw-text Base/LoRA predictions resume from the Core300 outputs and infer New200 only.
seed_if_missing "$CORE_RAW_QWEN/base_raw_text_predictions.jsonl" "$OUT/qwen/gt_raw_base_predictions.jsonl"
seed_if_missing "$CORE_RAW_QWEN/adapter_raw_text_predictions.jsonl" "$OUT/qwen/gt_raw_lora_predictions.jsonl"
qwen_infer qwen_gt_raw_base_new200 "$OUT/qwen/gt_raw_base_predictions.jsonl" "$RUNTIME/gt_raw_text_expanded500.jsonl"
qwen_infer qwen_gt_raw_lora_new200 "$OUT/qwen/gt_raw_lora_predictions.jsonl" "$RUNTIME/gt_raw_text_expanded500.jsonl" "$QWEN_ADAPTER"
qwen_score_pair score_gt_raw_2x2 "$OUT/qwen/gt_raw_base_predictions.jsonl" \
  "$OUT/qwen/gt_raw_lora_predictions.jsonl" "$OUT/qwen/gt_raw_base_vs_lora.json"

# Experiment 3 main route: one complete V3 recovery chain, then Base/LoRA Qwen control.
seed_if_missing "$CORE_FULL_BASE" "$OUT/qwen/v3_complete_base_predictions.jsonl"
seed_if_missing "$CORE_NIGHTLY/full_chain_qwen_predictions.jsonl" "$OUT/qwen/v3_complete_lora_predictions.jsonl"
qwen_infer qwen_v3_complete_base_new200 "$OUT/qwen/v3_complete_base_predictions.jsonl" "$OUT/v3_complete_extraction.jsonl"
qwen_infer qwen_v3_complete_lora_new200 "$OUT/qwen/v3_complete_lora_predictions.jsonl" "$OUT/v3_complete_extraction.jsonl" "$QWEN_ADAPTER"
qwen_score_pair score_v3_complete_base_vs_lora "$OUT/qwen/v3_complete_base_predictions.jsonl" \
  "$OUT/qwen/v3_complete_lora_predictions.jsonl" "$OUT/qwen/v3_complete_base_vs_lora.json"

# Traditional routes: OCR only New200, merge with the frozen Core300 OCR text, then rank all 500.
TESS_ROOT="$ROOT/.venvs/tesseract_baseline/root"
TESSERACT="$TESS_ROOT/usr/bin/tesseract"
require_path "$TESSERACT"
export LD_LIBRARY_PATH="$TESS_ROOT/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TESSDATA_PREFIX="$TESS_ROOT/usr/share/tesseract-ocr/4.00/tessdata"
run_phase tesseract_new200 "$PY" -u "$SCORE_TASK/scripts/run_external_ocr.py" \
  --method tesseract --benchmark-root "$RUNTIME/compat_new200" \
  --output "$OUT/traditional/tesseract_new200.jsonl" --lang eng --psm 3 --tesseract-cmd "$TESSERACT"
run_phase merge_tesseract_expanded500 merge_jsonl \
  "$CORE_NIGHTLY/tesseract_raw_text.jsonl" "$OUT/traditional/tesseract_new200.jsonl" \
  "$OUT/traditional/tesseract_expanded500.jsonl" resume_id 500

PADDLE_PY="$ROOT/.venvs/paddleocr_baseline/bin/python"
require_path "$PADDLE_PY"
run_phase paddle_segmented_new200 "$PADDLE_PY" -u "$SCORE_TASK/scripts/run_paddle_segmented_ocr.py" \
  --benchmark-root "$RUNTIME/compat_new200" --output "$OUT/traditional/paddle_segmented_new200.jsonl" \
  --summary "$OUT/traditional/paddle_segmented_new200_summary.json" --lang en --page-height 960 --overlap 96
run_phase merge_paddle_expanded500 merge_jsonl \
  "$CORE_NIGHTLY/paddle_segmented_raw_text.jsonl" "$OUT/traditional/paddle_segmented_new200.jsonl" \
  "$OUT/traditional/paddle_segmented_expanded500.jsonl" resume_id 500

run_text_route gt_raw_bm25 bm25 gt_raw_text
run_text_route gt_raw_bge bge_en gt_raw_text
run_text_route tesseract_bm25 bm25 external_jsonl "$OUT/traditional/tesseract_expanded500.jsonl"
run_text_route tesseract_bge bge_en external_jsonl "$OUT/traditional/tesseract_expanded500.jsonl"
run_text_route paddle_segmented_bm25 bm25 external_jsonl "$OUT/traditional/paddle_segmented_expanded500.jsonl"
run_text_route paddle_segmented_bge bge_en external_jsonl "$OUT/traditional/paddle_segmented_expanded500.jsonl"

cat > "$OUT/RESULT_INDEX.md" <<EOF
# Benchmark V2.1 results index

This run keeps the original three experiment categories and reports only **Core300** and **Expanded500**.
Boundary200 is an internal component of Expanded500 and is not a separate presentation table.

## Experiment 1 — OCR extraction

- Core300 zero-shot: $CORE_ZERO_RUN/summary.json
- Core300 V3: $CORE_V3_RUN/summary.json
- Expanded500 zero-shot: $ZERO_RUN/summary.json
- Expanded500 V3: $V3_RUN/summary.json
- Expanded500 V3 BERTScore: $V3_RUN/semantic_metrics_bertscore.json

## Experiment 2 — Qwen 2x2 ablation

- Core300 GT JSON, Base vs LoRA: $CORE_QWEN/final_comparison.json
- Core300 GT raw text outputs: $CORE_RAW_QWEN
- GT JSON, Base vs LoRA: $OUT/qwen/gt_json_base_vs_lora.json
- GT raw text, Base vs LoRA: $OUT/qwen/gt_raw_base_vs_lora.json

## Experiment 3 — complete system and traditional baselines

- Core300 complete/traditional report: $CORE_NIGHTLY/final_report.md
- V3 complete recovery, Base vs LoRA Qwen: $OUT/qwen/v3_complete_base_vs_lora.json
- V3 recovery audit: $OUT/v3_complete_extraction_summary.json
- GT raw + BM25/BGE: $OUT/traditional/gt_raw_bm25_ranking.json and gt_raw_bge_ranking.json
- Tesseract + BM25/BGE: $OUT/traditional/tesseract_bm25_ranking.json and tesseract_bge_ranking.json
- Paddle segmented + BM25/BGE: $OUT/traditional/paddle_segmented_bm25_ranking.json and paddle_segmented_bge_ranking.json

All detailed logs: $LOGS
Phase status: $STATUS
EOF

echo "BENCHMARK_V21_DONE run_id=$RUN_ID"
echo "RESULT_INDEX=$OUT/RESULT_INDEX.md"
echo "STATUS_FILE=$STATUS"
