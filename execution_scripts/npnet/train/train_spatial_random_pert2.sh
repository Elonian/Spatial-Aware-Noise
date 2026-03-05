#!/bin/bash
set -e

# ============================================================================
# NPNet Training — spatial_random_50_2048_pert2, num_perturbations=2
# Model: svd_unet+unet | Pipeline: SDXL | Data: 80,068 samples
# ============================================================================

# ------------------------------- pip installs -------------------------------
pip install -r /mntdatalora/src/Spatial-Aware-Noise/requirements.txt
pip install einops pandas

# --------------------------------- paths ------------------------------------
PROJECT_ROOT="/mntdatalora/src/Spatial-Aware-Noise"
NPNET_DIR="${PROJECT_ROOT}/scripts/spatialNet"

DATASET="spatial_random_50_2048_pert2"
DATA_DIR="${PROJECT_ROOT}/data/npnet/${DATASET}/data"
PROMPT_PATH="${PROJECT_ROOT}/data/npnet/${DATASET}/prompt_index_mapping.jsonl"
PRETRAINED_PATH="${PROJECT_ROOT}/scripts/spatialNet/noise_prompt_model_ckpt"
SAVE_CKPT_PATH="${PROJECT_ROOT}/checkpoints/npnet/${DATASET}"
LOG_DIR="${PROJECT_ROOT}/logs/npnet/${DATASET}"

# Create output directories
mkdir -p "${SAVE_CKPT_PATH}"
mkdir -p "${LOG_DIR}"

# -------------------------------- training ----------------------------------
cd "${NPNET_DIR}"

python main.py \
  --pipeline SDXL \
  --model svd_unet+unet \
  --train True \
  --pick True \
  --epochs 100 \
  --batch-size 64 \
  --num-workers 2 \
  --size 1024 \
  --save-freq 10 \
  --data-dir "${DATA_DIR}" \
  --prompt-path "${PROMPT_PATH}" \
  --pretrained-path "${PRETRAINED_PATH}" \
  --save-ckpt-path "${SAVE_CKPT_PATH}/${DATASET}" \
  --log-dir "${LOG_DIR}"

echo "✓ Training complete: ${DATASET} (num_perturbations=2)"
