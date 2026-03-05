#!/bin/bash
set -euo pipefail

ROOT="/mntdatalora/src/Spatial-Aware-Noise"
pip install einops

python "${ROOT}/scripts/dataPreparation/gaussian_preserving_perturbation.py" \
    --mode generate_dataset \
    --eval_csv  "${ROOT}/outputs/spatial_seed_generation/SDXL_spatial_seeds/eval_results/eval_results_combined.csv" \
    --latent_dir "${ROOT}/outputs/spatial_seed_generation/SDXL_spatial_seeds/latents" \
    --output_dir "${ROOT}/data/npnet/spatial/first50_v1" \
    --num_perturbations 1 \
    --min_score 1.0 \
    --seed 42 \
    --num_workers 8
