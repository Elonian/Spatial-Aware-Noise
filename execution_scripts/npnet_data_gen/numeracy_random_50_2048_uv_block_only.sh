#!/bin/bash
set -euo pipefail

ROOT="/mntdatalora/src/Spatial-Aware-Noise"
pip install einops

python "${ROOT}/scripts/dataPreparation/random_orthogonal_u_perturbation_block_only.py" \
    --mode generate_dataset \
    --eval_csv  "${ROOT}/outputs/numeracy_seed_generation_random/SDXL_numeracy_seeds_random/eval_results_vllm/eval_results_vllm_combined.csv" \
    --latent_dir "${ROOT}/outputs/numeracy_seed_generation_random/SDXL_numeracy_seeds_random/latents" \
    --output_dir "${ROOT}/data/npnet/numeracy/random_50_2048_uv_block_only" \
    --num_perturbations 1 \
    --min_score 1.0 \
    --seed 42 \
    --num_workers 8
