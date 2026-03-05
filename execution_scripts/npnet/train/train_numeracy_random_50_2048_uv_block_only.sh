#!/bin/bash
set -e

# ============================================================================
# NPNet Training — numeracy/random_50_2048_uv_block_only
#   (UV block-only: orthogonal U+V perturbation + canonical block rotation, NO random P)
# Model: svd_unet+unet | Pipeline: SDXL
# ============================================================================

pip install -r /mntdatalora/src/Spatial-Aware-Noise/requirements.txt
pip install einops pandas

PROJECT_ROOT="/mntdatalora/src/Spatial-Aware-Noise"
NPNET_DIR="${PROJECT_ROOT}/scripts/spatialNet"

DATASET="numeracy/random_50_2048_uv_block_only"
DATA_DIR="${PROJECT_ROOT}/data/npnet/${DATASET}/data"
PROMPT_PATH="${PROJECT_ROOT}/data/npnet/${DATASET}/prompt_index_mapping.jsonl"
PRETRAINED_PATH="${PROJECT_ROOT}/scripts/spatialNet/noise_prompt_model_ckpt"
SAVE_CKPT_PATH="${PROJECT_ROOT}/checkpoints/npnet/numeracy_random_50_2048_uv_block_only"
LOG_DIR="${PROJECT_ROOT}/logs/npnet/numeracy_random_50_2048_uv_block_only"

mkdir -p "${SAVE_CKPT_PATH}"
mkdir -p "${LOG_DIR}"

cd "${NPNET_DIR}"

python main.py \
  --pipeline SDXL \
  --model svd_unet+unet \
  --train True \
  --pick True \
  --epochs 100 \
  --batch-size 64 \
  --num-workers 8 \
  --size 1024 \
  --save-freq 10 \
  --data-dir "${DATA_DIR}" \
  --prompt-path "${PROMPT_PATH}" \
  --pretrained-path "${PRETRAINED_PATH}" \
  --save-ckpt-path "${SAVE_CKPT_PATH}/numeracy_random_50_2048_uv_block_only" \
  --log-dir "${LOG_DIR}"

echo "✓ Training complete: numeracy_random_50_2048_uv_block_only"
