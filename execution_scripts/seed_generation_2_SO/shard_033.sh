#!/usr/bin/env bash
# ============================================================================ #
# Shard shard_033  ---  prompts [4453, 4497)  (44 prompts)
# 2 Subject-Object Spatial Relations
# Per-prompt random seeds: 50 seeds randomly selected from [50, 2048] per prompt
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[shard_033] Installing dependencies ..."
apt-get update -qq
pip install -q -r "${REPO_ROOT}/requirements.txt"

CONFIG="${REPO_ROOT}/configs/pipelines/sdxl/spatial_seed_generation_2_SO.yml"
PYTHON_SCRIPT="${REPO_ROOT}/scripts/generate_spatial_seeds.py"

PROMPT_START=4453
PROMPT_END=4497

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${REPO_ROOT}/logs/spatial_seed_generation_2_SO/SDXL_spatial_seeds_2_SO"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/shard_033_${TIMESTAMP}.log"

echo "================================================================"
echo "  shard_033  ---  SDXL Spatial Seed Generation (2 S-O)"
echo "  Prompts  : [${PROMPT_START}, ${PROMPT_END})"
echo "  Seeds    : 50 random seeds per prompt from [50, 2048]"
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

echo ""
echo "================================================================"
echo "  shard_033 finished at: $(date)"
echo "  Exit code: ${EXIT_CODE}"
echo "  Shell log: ${SHELL_LOG}"
echo "================================================================"

{
    echo ""
    echo "================================================================"
    echo "  shard_033 finished at: $(date)"
    echo "  Exit code: ${EXIT_CODE}"
    echo "================================================================"
} >> "${SHELL_LOG}"

exit "${EXIT_CODE}"
