#!/usr/bin/env python3
"""Generate 60 shard shell scripts for spatial seed generation."""
import os, math, stat

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "execution_scripts", "seed_generation")
os.makedirs(OUT_DIR, exist_ok=True)

TOTAL_PROMPTS = 10000
NUM_SHARDS = 60
CHUNK = math.ceil(TOTAL_PROMPTS / NUM_SHARDS)  # 167

TEMPLATE = r'''#!/usr/bin/env bash
# ============================================================================ #
# Shard {shard_id:02d} / 59  ---  prompts [{p_start}, {p_end})  ({p_count} prompts)
# Seeds 0..49  (50 images per prompt)
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
REPO_ROOT="$(cd "${{SCRIPT_DIR}}/../../" && pwd)"

# ---------------------------------------------------------------------------- #
# Install dependencies
# ---------------------------------------------------------------------------- #
echo "[shard {shard_id:02d}] Installing dependencies ..."
apt-get update -qq
pip install -q -r "${{REPO_ROOT}}/requirements.txt"

CONFIG="${{REPO_ROOT}}/configs/pipelines/sdxl/spatial_seed_generation.yml"
PYTHON_SCRIPT="${{REPO_ROOT}}/scripts/generate_spatial_seeds.py"

PROMPT_START={p_start}
PROMPT_END={p_end}
SEED_START=0
SEED_END=49

# ---------------------------------------------------------------------------- #
# Logging
# ---------------------------------------------------------------------------- #
LOG_DIR="${{REPO_ROOT}}/logs/spatial_seed_generation/SDXL_spatial_seeds"
mkdir -p "${{LOG_DIR}}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${{LOG_DIR}}/shard_{shard_id:02d}_${{TIMESTAMP}}.log"

echo "================================================================"
echo "  Shard {shard_id:02d} / 59  ---  SDXL Spatial Seed Generation"
echo "  Prompts  : [${{PROMPT_START}}, ${{PROMPT_END}})"
echo "  Seeds    : [${{SEED_START}}, ${{SEED_END}}]"
echo "  Shell log: ${{SHELL_LOG}}"
echo "  Started  : $(date)"
echo "================================================================"

cd "${{REPO_ROOT}}"

python "${{PYTHON_SCRIPT}}" \
    --config "${{CONFIG}}" \
    --prompt_start "${{PROMPT_START}}" \
    --prompt_end   "${{PROMPT_END}}" \
    --seed_start   "${{SEED_START}}" \
    --seed_end     "${{SEED_END}}" \
    2>&1 | tee -a "${{SHELL_LOG}}"

EXIT_CODE=${{PIPESTATUS[0]}}

echo ""
echo "================================================================"
echo "  Shard {shard_id:02d} finished at: $(date)"
echo "  Exit code: ${{EXIT_CODE}}"
echo "  Shell log: ${{SHELL_LOG}}"
echo "================================================================"

{{
    echo ""
    echo "================================================================"
    echo "  Shard {shard_id:02d} finished at: $(date)"
    echo "  Exit code: ${{EXIT_CODE}}"
    echo "================================================================"
}} >> "${{SHELL_LOG}}"

exit "${{EXIT_CODE}}"
'''

for shard in range(NUM_SHARDS):
    p_start = shard * CHUNK
    p_end   = min((shard + 1) * CHUNK, TOTAL_PROMPTS)
    p_count = p_end - p_start

    content = TEMPLATE.format(
        shard_id=shard,
        p_start=p_start,
        p_end=p_end,
        p_count=p_count,
    )

    fpath = os.path.join(OUT_DIR, f"shard_{shard:02d}.sh")
    with open(fpath, "w") as f:
        f.write(content)
    os.chmod(fpath, os.stat(fpath).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

print(f"Created {NUM_SHARDS} shard scripts in {os.path.abspath(OUT_DIR)}/")
print(f"  Chunk size : {CHUNK} prompts per shard")
print(f"  Last shard : prompts [{(NUM_SHARDS-1)*CHUNK}, {TOTAL_PROMPTS})")
