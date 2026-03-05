#!/usr/bin/env bash
# ============================================================================ #
# vLLM Evaluation - Only Missing Images
# 
# This script:
# 1. Merges all existing eval CSVs into one temporary file
# 2. Uses --existing_csv to skip already-evaluated images
# 3. Writes ONLY the missing evaluations to a NEW CSV file
# ============================================================================ #

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

echo "[vllm-eval MISSING ONLY] Installing dependencies ..."
pip install -q vllm qwen-vl-utils || true
pip install -q -r "${REPO_ROOT}/requirements.txt" || true

# ---------------------------------------------------------------------------- #
# Paths
# ---------------------------------------------------------------------------- #
IMAGES_DIR="${REPO_ROOT}/outputs/spatial_seed_generation_random/SDXL_spatial_seeds_random/images"
PROMPTS_CSV="${REPO_ROOT}/data/spatial/spatial_prompts_train.csv"
EVAL_SCRIPT="${REPO_ROOT}/evaluation/qwenvl_inference_vllm.py"
CACHE_DIR="${REPO_ROOT}/cache_weights"

EVAL_RESULTS_DIR="${REPO_ROOT}/outputs/spatial_seed_generation_random/SDXL_spatial_seeds_random/eval_results_vllm"

# Output: NEW file for missing evals only (does NOT overwrite existing shards)
OUTPUT_CSV="${EVAL_RESULTS_DIR}/eval_vllm_missing_only.csv"

# Temporary merged file of all existing evaluations
MERGED_CSV="${EVAL_RESULTS_DIR}/_merged_existing_all.csv"

LOG_DIR="${REPO_ROOT}/logs/spatial_evaluation_vllm"
mkdir -p "${LOG_DIR}" "${EVAL_RESULTS_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHELL_LOG="${LOG_DIR}/eval_vllm_missing_only_${TIMESTAMP}.log"

# ---------------------------------------------------------------------------- #
# Step 1: Merge all existing CSVs into one file
# ---------------------------------------------------------------------------- #
echo "================================================================"
echo "  Step 1: Merging existing evaluation CSVs..."
echo "================================================================"

# First, write header
echo "image_path,prompt_id,seed,prompt,relation_idx,subject,relation,object,query1_response,query2_response,vlm_answer,binary_score" > "${MERGED_CSV}"

# Then concatenate all shard CSVs (some have headers, some don't)
for csv_file in "${EVAL_RESULTS_DIR}"/eval_vllm_shard_*.csv; do
    if [[ -f "$csv_file" ]]; then
        # Check if file has header (first field is "image_path")
        first_field=$(head -1 "$csv_file" | cut -d',' -f1)
        if [[ "$first_field" == "image_path" ]]; then
            # Has header - skip first line
            tail -n +2 "$csv_file" >> "${MERGED_CSV}"
        else
            # No header - cat entire file
            cat "$csv_file" >> "${MERGED_CSV}"
        fi
    fi
done

MERGED_COUNT=$(wc -l < "${MERGED_CSV}")
echo "  Merged $((MERGED_COUNT - 1)) evaluation rows into: ${MERGED_CSV}"

# ---------------------------------------------------------------------------- #
# Step 2: Run evaluation with --existing_csv (will skip all merged rows)
# ---------------------------------------------------------------------------- #
echo ""
echo "================================================================"
echo "  Step 2: Evaluating ONLY missing images..."
echo "  Existing CSV: ${MERGED_CSV} (will be skipped)"
echo "  Output CSV  : ${OUTPUT_CSV} (NEW file, missing evals only)"
echo "  Shell log   : ${SHELL_LOG}"
echo "  Started     : $(date)"
echo "================================================================"

{
  python "${EVAL_SCRIPT}" \
    --model_name "Qwen/Qwen2.5-VL-7B-Instruct" \
    --cache_dir "${CACHE_DIR}" \
    --images_dir "${IMAGES_DIR}" \
    --prompts_csv "${PROMPTS_CSV}" \
    --output_csv "${OUTPUT_CSV}" \
    --existing_csv "${MERGED_CSV}" \
    --no_resume \
    --max_num_seqs 32 \
    --gpu_memory_utilization 0.90
} 2>&1 | tee -a "${SHELL_LOG}"

EXIT_CODE=${PIPESTATUS[0]}

# ---------------------------------------------------------------------------- #
# Summary
# ---------------------------------------------------------------------------- #
echo ""
echo "================================================================"
echo "  vLLM Evaluation (Missing Only) finished at: $(date)"
echo "  Exit code: ${EXIT_CODE}"
echo "================================================================"

if [[ -f "${OUTPUT_CSV}" ]]; then
    NEW_COUNT=$(wc -l < "${OUTPUT_CSV}")
    echo "  New evaluations: $((NEW_COUNT - 1)) rows"
    echo "  Output file: ${OUTPUT_CSV}"
fi

echo ""
echo "  NOTE: Original shard CSVs are UNTOUCHED."
echo "  To get complete results, merge ${OUTPUT_CSV} with existing shards."
echo "================================================================"
