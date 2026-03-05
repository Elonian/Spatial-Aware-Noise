#!/usr/bin/env bash
# ============================================================================ #
# Remaining Shard r26  ---  34 prompts (IDs from JSON)
# Seeds 0..49  (50 images per prompt)  |  skip_existing=True
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[shard r26] Installing dependencies ..."
apt-get update -qq
pip install -q -r "${REPO_ROOT}/requirements.txt"

CONFIG="${REPO_ROOT}/configs/pipelines/sdxl/spatial_seed_generation.yml"
PYTHON_SCRIPT="${REPO_ROOT}/scripts/generate_spatial_seeds.py"
PROMPT_IDS="${SCRIPT_DIR}/prompt_ids/shard_r26.json"

SEED_START=0
SEED_END=49

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/spatial_seed_generation/SDXL_spatial_seeds"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/shard_r26_${TIMESTAMP}.log"

echo "================================================================"
echo "  Remaining Shard r26  ---  34 prompts"
echo "  Prompt IDs : ${PROMPT_IDS}"
echo "  Seeds      : [${SEED_START}, ${SEED_END}]"
echo "  Shell log  : ${SHELL_LOG}"
echo "  Started    : $(date)"
echo "================================================================"

cd "${REPO_ROOT}"

python "${PYTHON_SCRIPT}" \
    --config "${CONFIG}" \
    --prompt_ids_file "${PROMPT_IDS}" \
    --seed_start "${SEED_START}" \
    --seed_end   "${SEED_END}" \
    2>&1 | tee -a "${SHELL_LOG}"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "================================================================"
echo "  Shard r26 finished at: $(date)"
echo "  Exit code: ${EXIT_CODE}"
echo "  Shell log: ${SHELL_LOG}"
echo "================================================================"
