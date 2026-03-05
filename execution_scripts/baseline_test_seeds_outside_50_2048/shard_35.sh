#!/usr/bin/env bash
# ============================================================================ #
# Shard 35  ---  prompts [560, 576)  (16 prompts)
# baseline_test_seeds_outside_50_2048: 1 random seed from [0,49]∪[2049,5000]
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[shard 35] Installing dependencies ..."
apt-get update -qq
pip install -q -r "${REPO_ROOT}/requirements.txt"

CONFIG="${REPO_ROOT}/configs/pipelines/sdxl/baseline_test_seeds_outside_50_2048.yml"
PYTHON_SCRIPT="${REPO_ROOT}/scripts/generate_spatial_seeds.py"

PROMPT_START=560
PROMPT_END=576

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/baseline_test_seeds_outside_50_2048/baseline_test_seeds_outside_50_2048"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/shard_35_${TIMESTAMP}.log"

echo "================================================================"
echo "  Shard 35  ---  baseline_test_seeds_outside_50_2048"
echo "  Prompts  : [${PROMPT_START}, ${PROMPT_END})"
echo "  Seeds    : 1 random seed from [0,49]∪[2049,5000]"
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
echo "  Shard 35 finished at $(date) with exit code ${EXIT_CODE}"
echo "================================================================"

exit ${EXIT_CODE}
