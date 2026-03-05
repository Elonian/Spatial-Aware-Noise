#!/usr/bin/env python3
"""
Sigma-Only Latent Perturbation for NPNet Training Data
========================================================

This script creates training pairs (perturbed_latent, golden_latent) where
ONLY the singular values (Σ) are changed.  U and V are kept **identical**.

Mathematical formulation:
    1. Reshape latent [B, 4, 128, 128] → [B, 256, 256]
    2. SVD:  X = U @ diag(S) @ Vh
    3. Sample independent Gaussian B ~ N(0,1), get S' = svd(B).S
    4. Mix:  S_new = (1 - α) S + α S'       α ∈ [alpha_min, alpha_max]
    5. Re-sort S_new descending, clamp ≥ 1e-6
    6. Reconstruct:  X' = U @ diag(S_new) @ Vh
       (Same U, same Vh — NO orthogonal rotation at all)

Properties:
    - U similarity = 1.0  (U is untouched)
    - V similarity = 1.0  (V is untouched)
    - Σ changes smoothly controlled by α
    - NOT exactly Gaussian after perturbation (interpolated SVs),
      but approximately preserves distribution shape
    - Different seeds → different S', α → different perturbations

This is the "purest sigma perturbation" baseline — it tests whether NPNet
can learn to correct singular-value distortions when the rotation directions
(U, V) are already perfect.

Usage:
    # Demo
    python sigma_only_perturbation.py --mode demo

    # Generate NPNet dataset
    python sigma_only_perturbation.py --mode generate_dataset \\
        --eval_csv /path/to/eval.csv \\
        --latent_dir /path/to/latents \\
        --output_dir /path/to/output \\
        --num_perturbations 1

Author: Spatial-Aware-Noise Project
Date: 2026
"""

import os
import sys
import re
import csv
import json
import argparse
import math
import random
import multiprocessing as mp
from pathlib import Path
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass
from collections import defaultdict

import numpy as np
import torch
import einops
from tqdm import tqdm

# Add repo root for imports
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)


# ============================================================================ #
# Core Mathematical Functions
# ============================================================================ #

def latent_to_svd_matrix(latent: torch.Tensor) -> torch.Tensor:
    """
    Reshape latent tensor to 2D matrix for SVD (following Golden Noise paper).

    Args:
        latent: [B, 4, H, W] or [4, H, W] tensor

    Returns:
        [B, 2H, 2W] or [2H, 2W] matrix
    """
    if latent.dim() == 3:
        latent = latent.unsqueeze(0)

    # Rearrange: [B, (a*c), H, W] -> [B, (a*H), (c*W)] where a=2, c=2
    # This gives [B, 4, 128, 128] -> [B, 256, 256]
    matrix = einops.rearrange(latent, "b (a c) h w -> b (a h) (c w)", a=2, c=2)

    return matrix.squeeze(0) if matrix.shape[0] == 1 else matrix


def svd_matrix_to_latent(matrix: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """
    Reshape 2D matrix back to latent tensor.

    Args:
        matrix: [B, 2H, 2W] or [2H, 2W] matrix
        h, w: Original latent spatial dimensions

    Returns:
        [B, 4, H, W] or [4, H, W] tensor
    """
    if matrix.dim() == 2:
        matrix = matrix.unsqueeze(0)

    # Rearrange back: [B, (a*H), (c*W)] -> [B, (a*c), H, W]
    latent = einops.rearrange(matrix, "b (a h) (c w) -> b (a c) h w", a=2, c=2, h=h, w=w)

    return latent.squeeze(0) if latent.shape[0] == 1 else latent


def compute_u_similarity(U1: torch.Tensor, U2: torch.Tensor,
                         k: int = None,
                         method: str = "column_aligned") -> float:
    """
    Compute similarity between two U matrices from SVD.

    Handles SVD ambiguities (sign flips) via sign-alignment.

    Args:
        U1, U2: [M, N] left singular vector matrices
        k: Number of top columns to compare (None = all)
        method: "column_aligned" or "subspace"

    Returns:
        Similarity score in [0, 1]
    """
    if k is None:
        k = min(U1.shape[1], U2.shape[1])

    U1 = U1[:, :k].clone()
    U2 = U2[:, :k].clone()

    if method == "column_aligned":
        # Sign-align columns and compute average absolute cosine similarity
        dot_products = torch.sum(U1 * U2, dim=0)  # [k]
        signs = torch.sign(dot_products)
        signs[signs == 0] = 1
        U2_aligned = U2 * signs

        # Column-wise cosine similarity
        cosines = torch.sum(U1 * U2_aligned, dim=0)
        return torch.mean(torch.abs(cosines)).item()

    elif method == "subspace":
        return (torch.norm(U1.T @ U2, 'fro') ** 2 / k).item()

    else:
        raise ValueError(f"Unknown method: {method}")


# ============================================================================ #
# Sigma-Only Perturbation
# ============================================================================ #

def perturb_sigma_only(
    X: torch.Tensor,
    seed: int = None,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> Tuple[torch.Tensor, dict]:
    """
    Sigma-Only Perturbation: mix singular values, keep U and V unchanged.

    Pipeline:
    1. SVD of X:  X = U @ diag(S) @ Vh
    2. Sample independent Gaussian B ~ N(0,1), get S' = svd(B).S
    3. Sample random alpha ∈ [alpha_min, alpha_max]
    4. Mix:  S_new = (1-α) S + α S'
    5. Re-sort S_new descending, clamp ≥ 1e-6
    6. Reconstruct:  X' = U @ diag(S_new) @ Vh

    Properties:
    - U is IDENTICAL (similarity = 1.0)
    - V is IDENTICAL (similarity = 1.0)
    - Only Σ changes, smoothly controlled by α
    - α = 0 → X' = X (no change)
    - α = 1 → fully replace Σ with independent Gaussian Σ'

    Args:
        X: [M, N] matrix (reshaped latent)
        seed: Master seed (controls alpha and B)
        alpha_min, alpha_max: Range for random alpha

    Returns:
        X': Perturbed matrix
        info: Dict with all sampled parameters and metrics
    """
    m, n = X.shape
    device = X.device
    dtype = X.dtype

    # ---- Sample params from master seed ----
    rng = random.Random(seed)
    b_seed = rng.randint(0, 2**31 - 1)          # seed for independent Gaussian B
    alpha = round(rng.uniform(alpha_min, alpha_max), 4)  # mixing coefficient

    # ---- Step 1: SVD of original X ----
    U_orig, S_orig, Vh_orig = torch.linalg.svd(X, full_matrices=False)

    # ---- Step 2: Sample another Gaussian B, get S' ----
    gen_b = torch.Generator(device='cpu').manual_seed(b_seed)
    B = torch.randn(m, n, generator=gen_b).to(device=device, dtype=dtype)
    S_prime = torch.linalg.svdvals(B)  # S' from independent Gaussian

    # ---- Step 3: Mix singular values ----
    S_new = (1.0 - alpha) * S_orig + alpha * S_prime

    # Re-sort descending (SVD convention)
    S_new = torch.sort(S_new, descending=True).values

    # Ensure positive
    S_new = torch.clamp(S_new, min=1e-6)

    # ---- Step 4: Reconstruct with ORIGINAL U and Vh ----
    X_perturbed = U_orig @ torch.diag(S_new) @ Vh_orig

    # ---- Verify similarities (should be ~1.0) ----
    U_out, S_out, Vh_out = torch.linalg.svd(X_perturbed, full_matrices=False)
    u_sim = compute_u_similarity(U_orig, U_out)
    v_sim = compute_u_similarity(Vh_orig.T, Vh_out.T)

    info = {
        "method": "sigma_only",
        "u_similarity": u_sim,
        "v_similarity": v_sim,
        "alpha": alpha,
        "b_seed": b_seed,
        "sigma_orig_norm": torch.norm(S_orig).item(),
        "sigma_prime_norm": torch.norm(S_prime).item(),
        "sigma_new_norm": torch.norm(S_new).item(),
        "sigma_change": torch.norm(S_orig - S_new).item() / (torch.norm(S_orig).item() + 1e-12),
        "original_mean": X.mean().item(),
        "original_std": X.std().item(),
        "perturbed_mean": X_perturbed.mean().item(),
        "perturbed_std": X_perturbed.std().item(),
        "frobenius_ratio": (torch.norm(X_perturbed) / (torch.norm(X) + 1e-12)).item(),
    }

    return X_perturbed, info


def perturb_latent_sigma_only(
    latent: torch.Tensor,
    seed: int = None,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> Tuple[torch.Tensor, dict]:
    """
    Full pipeline: Perturb a latent tensor using sigma-only mixing.

    Args:
        latent: [B, 4, H, W] or [4, H, W] latent tensor
        seed: Random seed
        alpha_min, alpha_max: Range for random alpha

    Returns:
        latent': Perturbed latent tensor
        info: Dict with metrics
    """
    squeeze_output = False
    if latent.dim() == 3:
        latent = latent.unsqueeze(0)
        squeeze_output = True

    b, c, h, w = latent.shape

    # Reshape to SVD matrix form
    X = latent_to_svd_matrix(latent)

    # Apply perturbation
    X_perturbed, info = perturb_sigma_only(
        X, seed=seed,
        alpha_min=alpha_min, alpha_max=alpha_max,
    )

    # Reshape back to latent form
    latent_perturbed = svd_matrix_to_latent(X_perturbed, h, w)

    if squeeze_output:
        latent_perturbed = latent_perturbed.squeeze(0)

    return latent_perturbed, info


# ============================================================================ #
# NPNet Dataset Generation
# ============================================================================ #

def _sanitize_prompt(prompt: str, max_len: int = 60) -> str:
    """Turn a prompt into a filesystem-safe slug."""
    slug = prompt.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug[:max_len].rstrip("_")


def build_latent_filename(prompt: str, prompt_id: int, seed: int) -> str:
    """Reconstruct the latent filename stem."""
    slug = _sanitize_prompt(prompt, max_len=60)
    return f"{slug}_{prompt_id}_{seed}"


def find_all_good_seeds(
    eval_csv: str,
    min_score: float = 1.0,
) -> List[Dict]:
    """
    Parse eval CSV and find ALL (prompt_id, seed) pairs with score >= min_score.

    Auto-detects CSV type:
        - spatial: uses 'binary_score' column
        - numeracy: uses 'is_correct' column
    """
    seed_scores: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    prompt_texts: Dict[int, str] = {}

    with open(eval_csv, "r") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "binary_score" in fieldnames:
            score_col = "binary_score"
            csv_type = "spatial"
        elif "is_correct" in fieldnames:
            score_col = "is_correct"
            csv_type = "numeracy"
        else:
            raise KeyError(
                f"Cannot detect eval CSV type. Expected 'binary_score' (spatial) "
                f"or 'is_correct' (numeracy). Found columns: {fieldnames}"
            )
        print(f"  Detected CSV type: {csv_type} (score column: '{score_col}')")

        for row in reader:
            # Skip truncated / malformed rows
            if row.get("prompt_id") is None or row.get("seed") is None:
                continue
            pid = int(row["prompt_id"])
            seed = int(row["seed"])
            raw = row[score_col]
            score = int(float(raw)) if raw not in ("", "None", "nan") else 0
            seed_scores[(pid, seed)].append(score)
            prompt_texts[pid] = row["prompt"]

    good: List[Dict] = []

    for (pid, seed), scores in seed_scores.items():
        avg = sum(scores) / len(scores) if scores else 0.0
        if avg >= min_score:
            good.append({
                "prompt_id": pid,
                "seed": seed,
                "score": avg,
                "prompt": prompt_texts[pid],
                "num_relations": len(scores),
            })

    good.sort(key=lambda x: (x["prompt_id"], x["seed"]))
    return good


def _process_one_target_sigma(args_tuple):
    """
    Worker: load one .pt target, perturb N times with sigma-only, save NPZ files.

    Supports resumption: skips NPZs that already exist on disk.

    Returns (list_of_global_indices, num_skipped, error_msg_or_None).
    """
    (pid, target_seed, latent_path, npz_dir_, num_pert,
     base_seed, start_idx, alpha_min, alpha_max) = args_tuple

    try:
        # ── Check which perturbations still need to be generated ──
        needed = []
        skipped = 0
        for pert_idx in range(num_pert):
            global_idx = start_idx + pert_idx
            npz_path = os.path.join(npz_dir_, f"{global_idx}.npz")
            if os.path.isfile(npz_path):
                skipped += 1
            else:
                needed.append((pert_idx, global_idx))

        # If everything already exists, skip loading the target
        if not needed:
            all_indices = [start_idx + i for i in range(num_pert)]
            return (all_indices, skipped, None)

        # ── Load target latent ──
        target_latent = torch.load(latent_path, map_location="cpu",
                                   weights_only=True)
        if target_latent.dim() == 3:
            target_latent = target_latent.unsqueeze(0)

        target_f32 = target_latent.float()
        X_target = latent_to_svd_matrix(target_f32)
        target_np = target_latent.squeeze(0).half().numpy()
        _, _, h, w = target_f32.shape

        saved_indices = []
        for pert_idx, global_idx in needed:
            # Derive unique seed per perturbation
            master_seed = base_seed + pid * 100_000 + target_seed * 1000 + pert_idx

            # Apply sigma-only perturbation
            X_perturbed, _ = perturb_sigma_only(
                X_target, seed=master_seed,
                alpha_min=alpha_min, alpha_max=alpha_max,
            )
            perturbed_latent = svd_matrix_to_latent(X_perturbed, h, w)

            # NPZ format: arr_0=input (perturbed), arr_1=target (golden), arr_2=index
            arr_0 = perturbed_latent.squeeze(0).half().numpy()
            arr_1 = target_np
            arr_2 = np.array(global_idx)

            npz_name = f"{global_idx}.npz"
            np.savez(os.path.join(npz_dir_, npz_name), arr_0, arr_1, arr_2)
            saved_indices.append(global_idx)

        # Include already-existing indices so caller's count is accurate
        existing_indices = [start_idx + i for i in range(num_pert)
                           if (i, start_idx + i) not in set(needed)]
        return (saved_indices + existing_indices, skipped, None)
    except Exception as exc:
        return ([], 0, f"[ERR] pid={pid} seed={target_seed}: {exc}")


def generate_npnet_dataset_sigma(
    eval_csv: str,
    latents_dir: str,
    prompts_csv: str,
    output_dir: str,
    num_perturbations: int = 1,
    min_score: float = 1.0,
    seed: int = 42,
    num_workers: int = 8,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> None:
    """
    Full pipeline: eval CSV → find good seeds → sigma-only perturbation → save NPZ.

    Args:
        eval_csv: Path to eval_results_combined.csv
        latents_dir: Directory containing .pt latent files
        prompts_csv: Path to prompts CSV (for reference)
        output_dir: Where to save NPZ files + JSONL
        num_perturbations: Number of perturbed inputs per good latent
        min_score: Minimum score (0-1) to consider a seed "good"
        seed: Base random seed
        num_workers: Number of parallel workers
        alpha_min, alpha_max: Range for random alpha
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Find good seeds ──────────────────────────────────────────── #
    print(f"Finding good (prompt, seed) pairs from: {eval_csv}")
    print(f"Minimum score threshold: {min_score}")
    print(f"Perturbation: Sigma-Only (NO orthogonal rotation)")
    print(f"  Alpha range: [{alpha_min}, {alpha_max}]")

    good_pairs = find_all_good_seeds(eval_csv, min_score=min_score)
    unique_pids = sorted(set(g["prompt_id"] for g in good_pairs))
    print(f"Found {len(good_pairs)} good pairs across {len(unique_pids)} unique prompts")

    if not good_pairs:
        print("No good pairs found! Try lowering --min_score.")
        return

    # ── 2. Index latent files ───────────────────────────────────────── #
    print(f"Pre-indexing latent files from: {latents_dir}")
    latent_index: Dict[str, str] = {}
    latent_sizes: Dict[str, int] = {}
    for entry in os.scandir(latents_dir):
        if entry.is_file() and entry.name.endswith(".pt"):
            latent_index[entry.name] = entry.path
            latent_sizes[entry.name] = entry.stat().st_size
    print(f"Indexed {len(latent_index)} .pt files")

    # ── 3. Build work items ─────────────────────────────────────────── #
    npz_dir = os.path.join(output_dir, "data")
    os.makedirs(npz_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, "prompt_index_mapping.jsonl")

    work_items = []
    missing_latents = 0
    empty_latents = 0
    global_idx = 0
    index_to_caption: Dict[int, str] = {}

    for g in good_pairs:
        pid = g["prompt_id"]
        target_seed = g["seed"]
        prompt_text = g["prompt"]

        latent_fname = f"{build_latent_filename(prompt_text, pid, target_seed)}.pt"

        if latent_fname not in latent_index:
            missing_latents += 1
            continue
        if latent_sizes[latent_fname] == 0:
            empty_latents += 1
            continue

        start_idx = global_idx
        for pert_idx in range(num_perturbations):
            index_to_caption[global_idx] = prompt_text
            global_idx += 1

        work_items.append((pid, target_seed, latent_index[latent_fname],
                           prompt_text, start_idx))

    total_indices = global_idx
    print(f"Work items: {len(work_items)} (missing={missing_latents}, empty={empty_latents})")
    print(f"Total NPZ indices: {total_indices}")

    # ── 4. Resume check ─────────────────────────────────────────────── #
    existing_npzs = sum(1 for e in os.scandir(npz_dir)
                        if e.is_file() and e.name.endswith(".npz")) \
                    if os.path.isdir(npz_dir) else 0
    if existing_npzs:
        print(f"[RESUME] {existing_npzs:,} existing NPZ files — will skip them")

    # ── 5. Generate ─────────────────────────────────────────────────── #
    pool_args = [
        (pid, tseed, lpath, npz_dir, num_perturbations, seed, sidx,
         alpha_min, alpha_max)
        for pid, tseed, lpath, _prompt, sidx in work_items
    ]

    total_pairs = 0
    total_targets = 0
    load_errors = 0
    total_skipped = 0

    eff_workers = min(num_workers, len(pool_args))
    print(f"Generating with {eff_workers} workers  "
          f"(perturbation = sigma-only, U+V UNCHANGED) ...")

    if eff_workers <= 1:
        for args_t in tqdm(pool_args, desc="Gen NPZ (sigma-only)"):
            idxs, sk, err = _process_one_target_sigma(args_t)
            if err:
                tqdm.write(err)
                load_errors += 1
            else:
                total_targets += 1
                total_pairs += len(idxs)
                total_skipped += sk
    else:
        with mp.Pool(processes=eff_workers) as pool:
            for idxs, sk, err in tqdm(
                pool.imap_unordered(_process_one_target_sigma, pool_args,
                                    chunksize=64),
                total=len(pool_args),
                desc=f"Gen NPZ (sigma-only, {eff_workers}w)",
            ):
                if err:
                    tqdm.write(err)
                    load_errors += 1
                else:
                    total_targets += 1
                    total_pairs += len(idxs)
                    total_skipped += sk

    if total_skipped:
        print(f"[RESUME] Skipped {total_skipped:,} already-existing NPZs")

    # ── 6. Write JSONL ──────────────────────────────────────────────── #
    with open(jsonl_path, "w") as f:
        for idx in range(total_indices):
            if idx in index_to_caption:
                f.write(json.dumps({"index": idx,
                                    "caption": index_to_caption[idx]}) + "\n")
    print(f"JSONL saved: {jsonl_path}  ({total_indices} entries)")

    # ── 7. Summary ──────────────────────────────────────────────────── #
    summary = {
        "version": "sigma_only",
        "perturbation_method": "sigma_only",
        "description": "Only singular values are changed via mixing with "
                       "an independent Gaussian's SVs. "
                       "U and V are kept IDENTICAL (no orthogonal rotation). "
                       "S_new = (1-α)S + αS', α random in [alpha_min, alpha_max].",
        "u_changed": False,
        "v_changed": False,
        "sigma_changed": True,
        "alpha_range": [alpha_min, alpha_max],
        "eval_csv": eval_csv,
        "latents_dir": latents_dir,
        "prompts_csv": prompts_csv,
        "output_dir": output_dir,
        "num_perturbations": num_perturbations,
        "min_score": min_score,
        "seed": seed,
        "total_good_pairs": len(good_pairs),
        "unique_prompts": len(unique_pids),
        "targets_loaded": total_targets,
        "missing_latents": missing_latents,
        "empty_latents": empty_latents + load_errors,
        "total_npz_pairs": total_pairs,
        "npz_dir": npz_dir,
        "jsonl_path": jsonl_path,
    }
    summary_path = os.path.join(output_dir, "generation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"NPNet Dataset Generation Complete")
    print(f"  Method: sigma_only  (U+V UNCHANGED, only Σ mixed)")
    print(f"  Alpha range: [{alpha_min}, {alpha_max}]")
    print(f"{'='*60}")
    print(f"Good (prompt, seed) pairs: {len(good_pairs)}")
    print(f"Unique prompts:            {len(unique_pids)}")
    print(f"Targets loaded:            {total_targets}")
    print(f"Missing latents:           {missing_latents}")
    print(f"Empty/corrupt:             {empty_latents + load_errors}")
    print(f"Perturbations/target:      {num_perturbations}")
    print(f"Total NPZ pairs:           {total_pairs}")
    if total_skipped:
        print(f"Skipped (resume):          {total_skipped}")
        print(f"Newly generated:           {total_pairs - total_skipped}")
    print(f"NPZ dir:                   {npz_dir}")
    print(f"JSONL:                     {jsonl_path}")
    print(f"{'='*60}")
    print(f"\nTo train NPNet:")
    print(f"  --data-dir  {npz_dir}")
    print(f"  --prompt-path  {jsonl_path}")
    print(f"  --pick True")


# ============================================================================ #
# Demo / Verification
# ============================================================================ #

def demo():
    """Demonstrate sigma-only perturbation."""
    print("=" * 70)
    print("DEMO: Sigma-Only Perturbation  (U and V UNCHANGED)")
    print("  S_new = (1-α)S + αS'    α ~ Uniform(0, 1)")
    print("  U' = U  (identical)")
    print("  V' = V  (identical)")
    print("=" * 70)

    torch.manual_seed(42)
    latent = torch.randn(1, 4, 128, 128)
    print(f"\nOriginal latent:  shape={list(latent.shape)}")
    print(f"  mean={latent.mean():.6f}  std={latent.std():.6f}")

    X = latent_to_svd_matrix(latent)
    U_orig, S_orig, Vh_orig = torch.linalg.svd(X, full_matrices=False)
    print(f"\nSVD matrix shape: {list(X.shape)}")
    print(f"  S[:5] = {[round(v, 2) for v in S_orig[:5].tolist()]}")

    print(f"\n" + "-" * 80)
    print(f"Running 10 perturbations with different seeds:")
    print(f"  (alpha randomly sampled from [0.0, 1.0] per seed)\n")
    print(f"{'Seed':>6s}  {'alpha':>7s}  {'U-sim':>7s}  {'V-sim':>7s}  "
          f"{'S change':>10s}  {'mean':>8s}  {'std':>8s}  {'Frob ratio':>10s}")
    print("-" * 80)

    for s in range(10):
        lat_pert, info = perturb_latent_sigma_only(latent.clone(), seed=s)
        print(f"{s:6d}  {info['alpha']:7.4f}  {info['u_similarity']:7.4f}  "
              f"{info['v_similarity']:7.4f}  "
              f"{info['sigma_change']:10.4f}  "
              f"{info['perturbed_mean']:8.5f}  "
              f"{info['perturbed_std']:8.5f}  "
              f"{info['frobenius_ratio']:10.6f}")

    # Detailed verification with last seed
    print(f"\n" + "-" * 80)
    print(f"Detailed verification (seed=9):")
    print(f"  U similarity (should be ~1.0):  {info['u_similarity']:.6f}")
    print(f"  V similarity (should be ~1.0):  {info['v_similarity']:.6f}")
    print(f"  Alpha used:                     {info['alpha']:.4f}")
    print(f"  Sigma change ratio:             {info['sigma_change']:.6f}")

    # Check Gaussianity of perturbed
    X_pert = latent_to_svd_matrix(lat_pert)
    x_flat = X_pert.flatten().cpu().numpy()
    print(f"\n  Gaussianity of perturbed matrix:")
    print(f"    mean     = {np.mean(x_flat):.6f}   (expect ~0)")
    print(f"    std      = {np.std(x_flat):.6f}    (expect ~1)")
    skew = float(np.mean((x_flat - np.mean(x_flat))**3) / np.std(x_flat)**3)
    kurt = float(np.mean((x_flat - np.mean(x_flat))**4) / np.std(x_flat)**4 - 3)
    print(f"    skewness = {skew:.6f}    (expect ~0)")
    print(f"    kurtosis = {kurt:.6f}    (expect ~0)")

    try:
        from scipy import stats as sp_stats
        _, pval = sp_stats.kstest(x_flat, "norm")
        print(f"    KS p-val = {pval:.4f}       (>0.01 = Gaussian)")
    except ImportError:
        pass

    # Show effect of alpha
    print(f"\n" + "-" * 80)
    print(f"Effect of alpha on sigma change (fixed seed=42):")
    print(f"{'alpha':>7s}  {'S change':>10s}  {'mean':>8s}  {'std':>8s}")
    print("-" * 40)

    for alpha in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        _, info_a = perturb_latent_sigma_only(
            latent.clone(), seed=42,
            alpha_min=alpha, alpha_max=alpha,
        )
        print(f"{alpha:7.2f}  {info_a['sigma_change']:10.4f}  "
              f"{info_a['perturbed_mean']:8.5f}  {info_a['perturbed_std']:8.5f}")

    print(f"\n{'='*70}")
    print("Summary:")
    print("  - U EXACTLY preserved (similarity ≈ 1.0)")
    print("  - V EXACTLY preserved (similarity ≈ 1.0)")
    print("  - Sigma smoothly interpolated between original and random Gaussian")
    print("  - Distribution approximately maintained")
    print("=" * 70)


# ============================================================================ #
# CLI
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(
        description="Sigma-Only Perturbation — only singular values change, "
                    "U and V are kept identical"
    )

    parser.add_argument("--mode", type=str, default="demo",
                        choices=["demo", "generate_dataset"],
                        help="demo: verify the method | generate_dataset: produce NPZ training data")

    # Paths (generate_dataset mode)
    parser.add_argument("--eval_csv", type=str, default=None,
                        help="Path to eval_results_combined.csv")
    parser.add_argument("--latent_dir", type=str, default=None,
                        help="Directory with .pt latent files")
    parser.add_argument("--prompts_csv", type=str, default=None,
                        help="Path to prompts CSV (for reference)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for NPZ + JSONL")

    # Generation params
    parser.add_argument("--num_perturbations", type=int, default=1,
                        help="Number of perturbations per good (prompt, seed)")
    parser.add_argument("--min_score", type=float, default=1.0,
                        help="Min average score to qualify as 'good' (0-1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Parallel workers")

    # Alpha range
    parser.add_argument("--alpha_min", type=float, default=0.0,
                        help="Min alpha for sigma mixing")
    parser.add_argument("--alpha_max", type=float, default=1.0,
                        help="Max alpha for sigma mixing")

    args = parser.parse_args()

    if args.mode == "demo":
        demo()

    elif args.mode == "generate_dataset":
        missing = []
        if args.eval_csv is None:
            missing.append("--eval_csv")
        if args.latent_dir is None:
            missing.append("--latent_dir")
        if args.output_dir is None:
            missing.append("--output_dir")
        if missing:
            print(f"Error: {', '.join(missing)} required for generate_dataset mode")
            return

        generate_npnet_dataset_sigma(
            eval_csv=args.eval_csv,
            latents_dir=args.latent_dir,
            prompts_csv=args.prompts_csv or "",
            output_dir=args.output_dir,
            num_perturbations=args.num_perturbations,
            min_score=args.min_score,
            seed=args.seed,
            num_workers=args.num_workers,
            alpha_min=args.alpha_min,
            alpha_max=args.alpha_max,
        )


if __name__ == "__main__":
    main()
