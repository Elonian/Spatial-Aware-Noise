#!/usr/bin/env bash
# ============================================================================ #
# vLLM RESUME Shard 10  ---  completing prompts [546, 551)
# Original shard range: [501, 551)
# Already done: [501, 546)  (45 prompt_ids)
# Missing: 5 prompt_ids: [546, 547, 548, 549, 550]
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[vllm-resume shard 10] Installing dependencies ..."
apt-get update -qq && apt-get install -qq -y gcc g++ > /dev/null 2>&1 || true

pip install -q vllm qwen-vl-utils || true
pip install -q -r "${REPO_ROOT}/requirements.txt" || true

# ---------------------------------------------------------------------------- #
# Paths
# ---------------------------------------------------------------------------- #
IMAGES_DIR="${REPO_ROOT}/outputs/spatial_seed_generation/SDXL_spatial_seeds/images"
PROMPTS_CSV="${REPO_ROOT}/data/spatial/spatial_prompts_train.csv"
EVAL_SCRIPT="${REPO_ROOT}/evaluation/qwenvl_inference_vllm.py"
CACHE_DIR="${REPO_ROOT}/cache_weights"

# Output — new CSV name to avoid overwriting the partial original
OUTPUT_DIR="${REPO_ROOT}/outputs/spatial_seed_generation/SDXL_spatial_seeds/eval_results"
OUTPUT_CSV="${OUTPUT_DIR}/eval_shard_10_vllm_resume.csv"

# Existing partial CSV — the script will skip any (image, relation) already in here
EXISTING_CSV="${OUTPUT_DIR}/eval_shard_10.csv"

# Prompt range — only the missing prompt_ids
PROMPT_START=546
PROMPT_END=551

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/spatial_evaluation_vllm_resume"
mkdir -p "${LOG_DIR}"
mkdir -p "${OUTPUT_DIR}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/resume_shard_10_${TIMESTAMP}.log"

echo "================================================================"
echo "  vLLM RESUME Shard 10  ---  Qwen2.5-VL-7B"
echo "  Missing prompts : [546, 551)  (5 prompt_ids)"
echo "  Existing CSV    : ${EXISTING_CSV}"
echo "  Output CSV      : ${OUTPUT_CSV}"
echo "  Shell log       : ${SHELL_LOG}"
echo "  Started         : $(date)"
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

# Pass existing CSV so script can skip already-evaluated (image, relation) pairs
if [[ -f "${EXISTING_CSV}" ]]; then
    echo "  Using existing eval CSV: ${EXISTING_CSV}"
    CMD+=(--existing_csv "${EXISTING_CSV}")
fi

"${CMD[@]}" 2>&1 | tee -a "${SHELL_LOG}"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "================================================================"
echo "  vLLM RESUME Shard 10 finished at: $(date)"
echo "  Exit code: ${EXIT_CODE}"
echo "  Output   : ${OUTPUT_CSV}"
echo "================================================================"

{
    echo ""
    echo "================================================================"
    echo "  vLLM RESUME Shard 10 finished at: $(date)"
    echo "  Exit code: ${EXIT_CODE}"
    echo "================================================================"
} >> "${SHELL_LOG}"

exit "${EXIT_CODE}"
