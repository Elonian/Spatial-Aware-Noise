#!/usr/bin/env bash
# ============================================================================ #
# vLLM Evaluation Resume Script - Missing Prompts Only
# Evaluates 48 prompt_ids that were skipped in the original run
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

echo "[vllm-eval RESUME] Installing dependencies ..."
pip install -q vllm qwen-vl-utils || true
pip install -q -r "${REPO_ROOT}/requirements.txt" || true

IMAGES_DIR="${REPO_ROOT}/outputs/spatial_seed_generation_random/SDXL_spatial_seeds_random/images"
PROMPTS_CSV="${REPO_ROOT}/data/spatial/spatial_prompts_train.csv"
EVAL_SCRIPT="${REPO_ROOT}/evaluation/qwenvl_inference_vllm.py"
CACHE_DIR="${REPO_ROOT}/cache_weights"

OUTPUT_DIR="${REPO_ROOT}/outputs/spatial_seed_generation_random/SDXL_spatial_seeds_random/eval_results_vllm"
OUTPUT_CSV="${OUTPUT_DIR}/eval_vllm_resume_missing.csv"

LOG_DIR="${REPO_ROOT}/logs/spatial_evaluation_vllm"
mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/eval_vllm_resume_missing_${TIMESTAMP}.log"

# Missing prompt_ids extracted from verification
MISSING_PROMPT_IDS="154,193,194,195,196,197,198,199,210,211,212,213,214,215,216,217,218,783,813,1004,1081,1082,1083,1084,1085,1928,1929,1930,1931,1932,1933,1934,1935,2199,2200,2665,2666,2667,2668,2669,2670,2671,2672,2946,2947,2948,2949,2950"

echo "================================================================"
echo "  vLLM Evaluation RESUME - Missing Prompts"
echo "  Prompt IDs: ${MISSING_PROMPT_IDS}"
echo "  Output    : ${OUTPUT_CSV}"
echo "  Shell log : ${SHELL_LOG}"
echo "  Started   : $(date)"
echo "================================================================"

{
  python "${EVAL_SCRIPT}" \
    --model_name "Qwen/Qwen2.5-VL-7B-Instruct" \
    --cache_dir "${CACHE_DIR}" \
    --images_dir "${IMAGES_DIR}" \
    --prompts_csv "${PROMPTS_CSV}" \
    --output_csv "${OUTPUT_CSV}" \
    --prompt_ids "${MISSING_PROMPT_IDS}" \
    --max_num_seqs 32 \
    --gpu_memory_utilization 0.90
} 2>&1 | tee -a "${SHELL_LOG}"

echo "================================================================"
echo "  vLLM Evaluation RESUME finished at: $(date)"
echo "  Exit code: ${PIPESTATUS[0]}"
echo "  Output   : ${OUTPUT_CSV}"
echo "================================================================"
