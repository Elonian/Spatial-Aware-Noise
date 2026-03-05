#!/usr/bin/env bash
# ============================================================================ #
# Numeracy vLLM Evaluation Shard 09 / 19  ---  prompts [1081, 1201)
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[numeracy-eval shard 09] Installing dependencies ..."
apt-get update -qq && apt-get install -qq -y gcc g++ > /dev/null 2>&1 || true

pip install -q vllm qwen-vl-utils || true
pip install -q -r "${REPO_ROOT}/requirements.txt" || true

# ---------------------------------------------------------------------------- #
# Paths
# ---------------------------------------------------------------------------- #
IMAGES_DIR="${REPO_ROOT}/outputs/numeracy_seed_generation_random/SDXL_numeracy_seeds_random/images"
PROMPTS_CSV="${REPO_ROOT}/data/numeracy/numeracy_prompts_train.csv"
EVAL_SCRIPT="${REPO_ROOT}/evaluation/qwenvl_inference_vllm_numeracy.py"
CACHE_DIR="${REPO_ROOT}/cache_weights"

# Output
OUTPUT_DIR="${REPO_ROOT}/outputs/numeracy_seed_generation_random/SDXL_numeracy_seeds_random/eval_results_vllm"
OUTPUT_CSV="${OUTPUT_DIR}/eval_numeracy_shard_09.csv"

# Prompt range
PROMPT_START=1081
PROMPT_END=1201

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/numeracy_evaluation_vllm"
mkdir -p "${LOG_DIR}"
mkdir -p "${OUTPUT_DIR}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/eval_numeracy_shard_09_${TIMESTAMP}.log"

echo "================================================================"
echo "  Numeracy vLLM Evaluation Shard 09 / 19  ---  Qwen2.5-VL-7B"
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
echo "  Numeracy Evaluation Shard 09 finished at: $(date)"
echo "  Exit code: ${EXIT_CODE}"
echo "  Output   : ${OUTPUT_CSV}"
echo "================================================================"
