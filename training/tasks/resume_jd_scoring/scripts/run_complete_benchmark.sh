#!/usr/bin/env bash
set -euo pipefail
cd /root/resume
experiment_python=/root/miniconda3/envs/resume_train/bin/python
experiment_scripts=training/tasks/resume_jd_scoring/scripts
experiment_reports=training/tasks/resume_jd_scoring/reports/matching_benchmark_v1
experiment_output="$experiment_reports/05_complete_chain"
mkdir -p "$experiment_output"
trap 'echo "COMPLETE_CHAIN_FAILED exit=$?"' ERR
echo "EXTRACTION_STARTED $(date -Iseconds)"
"$experiment_python" -u "$experiment_scripts/run_v3_complete_extraction.py" \
  --benchmark-root data/matching_benchmark \
  --config training/tasks/resume_json_extraction/configs/task_v3_3000_final.yaml \
  --adapter-dir training/tasks/resume_json_extraction/outputs/v3_final/extraction_v3_3000_replay_v1_20260830_122017/checkpoint-epoch-2 \
  --seed-jsonl "$experiment_reports/04_end_to_end/v3_adapter_json_benchmark.jsonl" \
  --seed-summary "$experiment_reports/04_end_to_end/v3_adapter_json_benchmark_summary.json" \
  --output-jsonl "$experiment_output/v3_extraction.jsonl" \
  --output-summary "$experiment_output/v3_extraction_summary.json" \
  --device 1 --fresh-first-attempts > "$experiment_output/extraction.log" 2>&1
echo "EXTRACTION_FINISHED $(date -Iseconds)"
"$experiment_python" "$experiment_scripts/run_qwen_matching_baseline.py" \
  --benchmark-root data/matching_benchmark --model-path models/qwen-7b-chat \
  --condition v3_complete --external-jsonl "$experiment_output/v3_extraction.jsonl" \
  --output-jsonl "$experiment_output/qwen_predictions.jsonl" \
  --output-predictions "$experiment_output/qwen_scores.csv" --device 1 \
  --validate-only > "$experiment_output/qwen_input_validation.log" 2>&1
echo "QWEN_STARTED $(date -Iseconds)"
"$experiment_python" -u "$experiment_scripts/run_qwen_matching_baseline.py" \
  --benchmark-root data/matching_benchmark --model-path models/qwen-7b-chat \
  --condition v3_complete --external-jsonl "$experiment_output/v3_extraction.jsonl" \
  --output-jsonl "$experiment_output/qwen_predictions.jsonl" \
  --output-predictions "$experiment_output/qwen_scores.csv" --device 1 \
  --max-new-tokens 512 > "$experiment_output/qwen.log" 2>&1
echo "QWEN_FINISHED $(date -Iseconds)"
"$experiment_python" -u "$experiment_scripts/finalize_complete_benchmark.py" \
  --benchmark-root data/matching_benchmark --run-dir "$experiment_output" \
  --previous-comparison "$experiment_reports/baseline_comparison_v4_safe_normalization.json" \
  > "$experiment_output/finalize.log" 2>&1
echo "COMPLETE_CHAIN_FINISHED $(date -Iseconds)"
