#!/usr/bin/env bash
# ============================================================================ #
# Shard 13  ---  prompts [416, 448)  (32 prompts)
# reliable_seeds_top3_test: 1 seed from top-3 per relation
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[shard 13] Installing dependencies ..."
apt-get update -qq
pip install -q -r "${REPO_ROOT}/requirements.txt"

CONFIG="${REPO_ROOT}/configs/pipelines/sdxl/reliable_seeds_top3_test.yml"
PYTHON_SCRIPT="${REPO_ROOT}/scripts/reliable_image_generation.py"

PROMPT_START=416
PROMPT_END=448

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/reliable_seeds_top3_test/reliable_seeds_top3_test"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/shard_13_${TIMESTAMP}.log"

echo "================================================================"
echo "  Shard 13  ---  reliable_seeds_top3_test"
echo "  Prompts  : [${PROMPT_START}, ${PROMPT_END})"
echo "  Seeds    : 1 from top-3 per relation (reliable_seeds.json)"
echo "  Shell log: ${SHELL_LOG}"
echo "  Started  : $(date)"
echo "================================================================"

cd "${REPO_ROOT}"

python "${PYTHON_SCRIPT}" \
    --config "${CONFIG}" \
    --prompt_start "${PROMPT_START}" \
    --prompt_end   "${PROMPT_END}" \
    2>&1 | tee -a "${SHELL_LOG}"

EXIT_CODE=${PIPESTATUS[0]}

echo "================================================================"
echo "  Shard 13 finished at $(date) with exit code ${EXIT_CODE}"
echo "================================================================"

exit ${EXIT_CODE}
