#!/usr/bin/env bash
# ============================================================================ #
# vLLM Evaluation Shard 39 / 39  ---  prompts [9751, 10001)
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[vllm-eval shard 39] Installing dependencies ..."
apt-get update -qq && apt-get install -qq -y gcc g++ > /dev/null 2>&1 || true

pip install -q vllm qwen-vl-utils || true
pip install -q -r "${REPO_ROOT}/requirements.txt" || true

# ---------------------------------------------------------------------------- #
# Paths
# ---------------------------------------------------------------------------- #
IMAGES_DIR="${REPO_ROOT}/outputs/spatial_seed_generation_random/SDXL_spatial_seeds_random/images"
PROMPTS_CSV="${REPO_ROOT}/data/spatial/spatial_prompts_train.csv"
EVAL_SCRIPT="${REPO_ROOT}/evaluation/qwenvl_inference_vllm.py"
CACHE_DIR="${REPO_ROOT}/cache_weights"

# Output
OUTPUT_DIR="${REPO_ROOT}/outputs/spatial_seed_generation_random/SDXL_spatial_seeds_random/eval_results_vllm"
OUTPUT_CSV="${OUTPUT_DIR}/eval_vllm_shard_39.csv"

# Prompt range
PROMPT_START=2926
PROMPT_END=3001

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/spatial_evaluation_vllm"
mkdir -p "${LOG_DIR}"
mkdir -p "${OUTPUT_DIR}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/eval_vllm_shard_39_${TIMESTAMP}.log"

echo "================================================================"
echo "  vLLM Evaluation Shard 39 / 39  ---  Qwen2.5-VL-7B"
echo "  Prompts  : [${PROMPT_START}, ${PROMPT_END})"
echo "  Output   : ${OUTPUT_CSV}"
echo "  Shell log: ${SHELL_LOG}"
echo "  Started  : $(date)"
echo "================================================================"

cd "${REPO_ROOT}"

# Build the command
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
echo "  vLLM Evaluation Shard 39 finished at: $(date)"
echo "  Exit code: ${EXIT_CODE}"
echo "  Output   : ${OUTPUT_CSV}"
echo "================================================================"

{
    echo ""
    echo "================================================================"
    echo "  vLLM Evaluation Shard 39 finished at: $(date)"
    echo "  Exit code: ${EXIT_CODE}"
    echo "================================================================"
} >> "${SHELL_LOG}"

exit "${EXIT_CODE}"
