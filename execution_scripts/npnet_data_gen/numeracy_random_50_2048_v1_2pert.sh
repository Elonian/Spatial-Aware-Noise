#!/bin/bash
set -euo pipefail

ROOT="/mntdatalora/src/Spatial-Aware-Noise"
pip install einops

python "${ROOT}/scripts/dataPreparation/gaussian_preserving_perturbation.py" \
    --mode generate_dataset \
    --eval_csv  "${ROOT}/outputs/numeracy_seed_generation_random/SDXL_numeracy_seeds_random/eval_results_vllm/eval_results_vllm_combined.csv" \
    --latent_dir "${ROOT}/outputs/numeracy_seed_generation_random/SDXL_numeracy_seeds_random/latents" \
    --output_dir "${ROOT}/data/npnet/numeracy/random_50_2048_v1_2pert" \
    --num_perturbations 2 \
    --min_score 1.0 \
    --seed 42 \
    --num_workers 8
