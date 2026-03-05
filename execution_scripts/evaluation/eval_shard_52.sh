#!/usr/bin/env bash
# ============================================================================ #
# Evaluation Shard 52 / 59  ---  prompts [2601, 2651)
# Evaluating 50 seeds per prompt
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[eval shard 52] Installing system dependencies ..."
apt-get update -qq && apt-get install -qq -y gcc g++ > /dev/null 2>&1 || true

echo "[eval shard 52] Installing Python dependencies ..."
pip install -q --no-deps qwen-vl-utils || true
pip install -q -r "${REPO_ROOT}/requirements.txt" || true

# ---------------------------------------------------------------------------- #
# Paths
# ---------------------------------------------------------------------------- #
IMAGES_DIR="${REPO_ROOT}/outputs/spatial_seed_generation/SDXL_spatial_seeds/images"
PROMPTS_CSV="${REPO_ROOT}/data/spatial/spatial_prompts_train.csv"
EVAL_SCRIPT="${REPO_ROOT}/evaluation/qwenvl_inference.py"
CACHE_DIR="${REPO_ROOT}/cache_weights"

# Output
OUTPUT_DIR="${REPO_ROOT}/outputs/spatial_seed_generation/SDXL_spatial_seeds/eval_results"
OUTPUT_CSV="${OUTPUT_DIR}/eval_shard_52.csv"

# Prompt range
PROMPT_START=2601
PROMPT_END=2651

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/spatial_evaluation"
mkdir -p "${LOG_DIR}"
mkdir -p "${OUTPUT_DIR}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/eval_shard_52_${TIMESTAMP}.log"

echo "================================================================"
echo "  Evaluation Shard 52 / 59  ---  Qwen3-VL Spatial Eval"
echo "  Prompts  : [${PROMPT_START}, ${PROMPT_END})"
echo "  Output   : ${OUTPUT_CSV}"
echo "  Shell log: ${SHELL_LOG}"
echo "  Started  : $(date)"
echo "================================================================"

cd "${REPO_ROOT}"

python "${EVAL_SCRIPT}" \
    --images_dir "${IMAGES_DIR}" \
    --prompts_csv "${PROMPTS_CSV}" \
    --output_csv "${OUTPUT_CSV}" \
    --prompt_start "${PROMPT_START}" \
    --prompt_end "${PROMPT_END}" \
    --cache_dir "${CACHE_DIR}" \
    2>&1 | tee -a "${SHELL_LOG}"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "================================================================"
echo "  Evaluation Shard 52 finished at: $(date)"
echo "  Exit code: ${EXIT_CODE}"
echo "  Output   : ${OUTPUT_CSV}"
echo "  Shell log: ${SHELL_LOG}"
echo "================================================================"

{
    echo ""
    echo "================================================================"
    echo "  Evaluation Shard 52 finished at: $(date)"
    echo "  Exit code: ${EXIT_CODE}"
    echo "================================================================"
} >> "${SHELL_LOG}"

exit "${EXIT_CODE}"
