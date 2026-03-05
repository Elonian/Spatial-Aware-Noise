#!/bin/bash
set -euo pipefail

ROOT="/mntdatalora/src/Spatial-Aware-Noise"
pip install einops

python "${ROOT}/scripts/dataPreparation/random_orthogonal_u_perturbation.py" \
    --mode generate_dataset \
    --eval_csv  "${ROOT}/outputs/spatial_seed_generation/SDXL_spatial_seeds/eval_results/eval_results_combined.csv" \
    --latent_dir "${ROOT}/outputs/spatial_seed_generation/SDXL_spatial_seeds/latents" \
    --output_dir "${ROOT}/data/npnet/spatial/first50_uv" \
    --num_perturbations 1 \
    --min_score 1.0 \
    --seed 42 \
    --num_workers 8
