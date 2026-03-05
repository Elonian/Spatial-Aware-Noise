#!/usr/bin/env bash
# ============================================================================ #
# vLLM Evaluation -- Baseline seeds outside [50, 2048] -- Shard 02
# Prompts [428, 641)  (213 prompts, 1 image each)
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[eval_baseline_test_seeds_outside_50_2048 shard 02] Installing dependencies ..."
apt-get update -qq && apt-get install -qq -y gcc g++ > /dev/null 2>&1 || true

pip install -q vllm qwen-vl-utils || true
pip install -q -r "${REPO_ROOT}/requirements.txt" || true

# ---------------------------------------------------------------------------- #
# Paths
# ---------------------------------------------------------------------------- #
IMAGES_DIR="${REPO_ROOT}/outputs/baseline_test_seeds_outside_50_2048/baseline_test_seeds_outside_50_2048/images"
PROMPTS_CSV="${REPO_ROOT}/data/spatial/spatial_prompts_test_official.csv"
EVAL_SCRIPT="${REPO_ROOT}/evaluation/qwenvl_inference_vllm.py"
CACHE_DIR="${REPO_ROOT}/cache_weights"

# Output
OUTPUT_DIR="${REPO_ROOT}/outputs/baseline_test_seeds_outside_50_2048/baseline_test_seeds_outside_50_2048/eval_results_vllm"
OUTPUT_CSV="${OUTPUT_DIR}/eval_vllm_shard_02.csv"

# Prompt range
PROMPT_START=428
PROMPT_END=641

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/eval_baseline_test_seeds_outside_50_2048"
mkdir -p "${LOG_DIR}"
mkdir -p "${OUTPUT_DIR}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/eval_vllm_shard_02_${TIMESTAMP}.log"

echo "================================================================"
echo "  vLLM Evaluation -- Baseline seeds outside [50, 2048] -- Shard 02"
echo "  Prompts  : [${PROMPT_START}, ${PROMPT_END})  (213 prompts)"
echo "  Images   : ${IMAGES_DIR}"
echo "  Output   : ${OUTPUT_CSV}"
echo "  Shell log: ${SHELL_LOG}"
echo "  Started  : $(date)"
echo "================================================================"

cd "${REPO_ROOT}"

CMD=(
    python "${EVAL_SCRIPT}"
    --images_dir "${IMAGES_DIR}"
    --prompts_csv "${PROMPTS_CSV}"
    --output_csv "${OUTPUT_CSV}"
    --prompt_start "${PROMPT_START}"
    --prompt_end "${PROMPT_END}"
    --cache_dir "${CACHE_DIR}"
    --max_num_seqs 32
    --max_model_len 4096
    --gpu_memory_utilization 0.90
)

"${CMD[@]}" 2>&1 | tee -a "${SHELL_LOG}"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "================================================================"
echo "  Shard 02 finished at: $(date)"
echo "  Exit code: ${EXIT_CODE}"
echo "  Output   : ${OUTPUT_CSV}"
echo "================================================================"

exit ${EXIT_CODE}
