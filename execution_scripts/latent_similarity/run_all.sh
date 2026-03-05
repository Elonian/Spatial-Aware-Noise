#!/bin/bash
set -e

# ============================================================================
# Run ALL SVD Similarity evaluations sequentially
# Logs written to: logs/latent_similarity/<dataset>/svd_similarity.log
# CSV results to:  logs/latent_similarity/<dataset>/svd_results.csv
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

DATASETS=(
  # --- Spatial ---
  svd_sim_spatial_first50
  svd_sim_spatial_first50_perturb2
  svd_sim_spatial_first50_u_chnages_only
  svd_sim_spatial_random_50_2048
  svd_sim_spatial_random_50_2048_pert2
  svd_sim_spatial_random_50_2048_u_chnages_only
  svd_sim_spatial_random_50_2048_pert2_u_chnages_only
  # --- Numeracy first50 ---
  svd_sim_numeracy_first50
  svd_sim_numeracy_first50_perturb2
  svd_sim_numeracy_first50_uchange_only
  # --- Numeracy random ---
  svd_sim_numeracy_random_50_2048
  svd_sim_numeracy_random_50_2048_pert2
  svd_sim_numeracy_random_50_2048_perturb2
  svd_sim_numeracy_random_50_2048_pert2_perturb2
  svd_sim_numeracy_random_50_2048_u_changes_only
  svd_sim_numeracy_random_50_2048_pert2_u_chnages_only
)

echo "=============================================="
echo "Running SVD Similarity on ${#DATASETS[@]} datasets"
echo "=============================================="

for ds in "${DATASETS[@]}"; do
  echo ""
  echo ">>> ${ds} ..."
  bash "${SCRIPT_DIR}/${ds}.sh"
done

echo ""
echo "=============================================="
echo "ALL ${#DATASETS[@]} SVD similarity runs complete"
echo "=============================================="
