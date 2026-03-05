#!/usr/bin/env bash
# ============================================================================ #
# Shard 09 / 59  ---  prompts [1503, 1670)  (167 prompts)
# Seeds 0..49  (50 images per prompt)
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[shard 09] Installing dependencies ..."
apt-get update -qq
pip install -q -r "${REPO_ROOT}/requirements.txt"

CONFIG="${REPO_ROOT}/configs/pipelines/sdxl/spatial_seed_generation.yml"
PYTHON_SCRIPT="${REPO_ROOT}/scripts/generate_spatial_seeds.py"

PROMPT_START=1503
PROMPT_END=1670
SEED_START=0
SEED_END=49

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/spatial_seed_generation/SDXL_spatial_seeds"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/shard_09_${TIMESTAMP}.log"

echo "================================================================"
echo "  Shard 09 / 59  ---  SDXL Spatial Seed Generation"
echo "  Prompts  : [${PROMPT_START}, ${PROMPT_END})"
echo "  Seeds    : [${SEED_START}, ${SEED_END}]"
echo "  Shell log: ${SHELL_LOG}"
echo "  Started  : $(date)"
echo "================================================================"

cd "${REPO_ROOT}"

python "${PYTHON_SCRIPT}" \
    --config "${CONFIG}" \
    --prompt_start "${PROMPT_START}" \
    --prompt_end   "${PROMPT_END}" \
    --seed_start   "${SEED_START}" \
    --seed_end     "${SEED_END}" \
    2>&1 | tee -a "${SHELL_LOG}"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "================================================================"
echo "  Shard 09 finished at: $(date)"
echo "  Exit code: ${EXIT_CODE}"
echo "  Shell log: ${SHELL_LOG}"
echo "================================================================"

{
    echo ""
    echo "================================================================"
    echo "  Shard 09 finished at: $(date)"
    echo "  Exit code: ${EXIT_CODE}"
    echo "================================================================"
} >> "${SHELL_LOG}"

exit "${EXIT_CODE}"
