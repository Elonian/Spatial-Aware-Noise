#!/bin/bash
set -e

pip install einops pandas

# ============================================================================
# SVD Similarity — numeracy_random_50_2048_pert2_u_chnages_only
# ============================================================================

PROJECT_ROOT="/mntdatalora/src/Spatial-Aware-Noise"
EVAL_SCRIPT="${PROJECT_ROOT}/evaluation/latent_svd_similarity.py"

DATASET="numeracy_random_50_2048_pert2_u_chnages_only"
NPZ_DIR="${PROJECT_ROOT}/data/npnet/${DATASET}/data"
OUTPUT_DIR="${PROJECT_ROOT}/logs/latent_similarity/${DATASET}"
LOG_FILE="${OUTPUT_DIR}/svd_similarity.log"

mkdir -p "${OUTPUT_DIR}"

echo "=== SVD Similarity: ${DATASET} ===" | tee "${LOG_FILE}"
echo "NPZ Dir: ${NPZ_DIR}" | tee -a "${LOG_FILE}"
echo "Start: $(date)" | tee -a "${LOG_FILE}"

python "${EVAL_SCRIPT}" \
  --npz_dir "${NPZ_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --num_workers 8 \
  2>&1 | tee -a "${LOG_FILE}"

echo "End: $(date)" | tee -a "${LOG_FILE}"
echo "✓ Done: ${DATASET}"
