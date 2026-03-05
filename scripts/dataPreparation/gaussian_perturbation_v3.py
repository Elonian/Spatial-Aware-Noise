#!/usr/bin/env python3
"""
Gaussian Latent Perturbation V3 — Sigma Mixing with Random Alpha
================================================================

This version follows the exact same structure as gaussian_preserving_perturbation.py
but ONLY changes the singular value perturbation method:

Original (v1):
    - Pick random % of SVs, add random epsilon in [-ε, +ε], rescale

New (v3):
    - Sample another Gaussian matrix B
    - Get Σ' = svd(B).S
    - Mix: Σ_new = (1-α)Σ + αΣ' where α ∈ [0, 1] is random

Everything else is IDENTICAL:
    - Random similarity from [0.84, 0.95]
    - Random P orthogonal for conjugation: Q' = P @ Q_block @ P^T
    - Random R orthogonal for V change
    - Full dataset generation support (num_perturbations, JSONL, NPZ, etc.)

Mathematical formulation:
    1. SVD of target: A = U @ Σ @ V^T
    2. Sample B ~ N(0,1), get Σ' = svd(B).S
    3. Mix singular values: Σ_new = (1-α)Σ + αΣ', α ∈ [0,1] random
    4. Construct Q' = P @ Q_block(θ) @ P^T with θ = arccos(target_sim)
    5. Construct random orthogonal R
    6. Perturbed: A' = (Q' @ U) @ Σ_new @ (V @ R)^T

Properties:
    - U similarity exactly controlled via Q'
    - Σ changes by smooth interpolation (controlled by α)
    - NOT exactly Gaussian (interpolated SVs), but approximately preserves distribution
    - Different seeds → completely different perturbations

Usage:
    python gaussian_perturbation_v3.py --mode demo
    
    python gaussian_perturbation_v3.py --mode generate_dataset \
        --eval_csv /path/to/eval.csv \
        --latent_dir /path/to/latents \
        --output_dir /path/to/output \
        --num_perturbations 5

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
# Configuration
# ============================================================================ #

@dataclass
class PerturbationConfigV3:
    """Configuration for V3 perturbation generation"""
    # Latent shape: SD=[4,64,64], SDXL=[4,128,128]
    latent_channels: int = 4
    latent_size: int = 128  # H=W for square latents
    
    # Similarity range (randomly sampled)
    sim_min: float = 0.84
    sim_max: float = 0.95
    
    # Alpha range for sigma mixing (randomly sampled)
    alpha_min: float = 0.0
    alpha_max: float = 1.0
    
    # Number of perturbations per latent
    num_perturbations: int = 5
    
    # Random seed for reproducibility
    seed: int = 42


# ============================================================================ #
# Core Mathematical Functions (same as v1)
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


def make_block_rotation_matrix(n: int, theta: float, 
                                device: torch.device = None,
                                dtype: torch.dtype = None) -> torch.Tensor:
    """
    Create a block-diagonal rotation matrix with 2x2 rotation blocks.
    
    Each 2x2 block rotates by angle theta:
    [[cos(θ), -sin(θ)],
     [sin(θ),  cos(θ)]]
    
    This gives EXACT control over U similarity:
        similarity(U, U') = cos(θ)
    
    Args:
        n: Matrix size (must be even)
        theta: Rotation angle in radians
        device: Target device
        dtype: Target dtype
        
    Returns:
        [n, n] orthogonal rotation matrix
    """
    assert n % 2 == 0, f"Matrix size must be even, got {n}"
    
    Q = torch.eye(n, device=device, dtype=dtype)
    c = torch.cos(torch.tensor(theta, device=device, dtype=dtype))
    s = torch.sin(torch.tensor(theta, device=device, dtype=dtype))
    
    # 2x2 rotation block
    block = torch.tensor([[c, -s], [s, c]], device=device, dtype=dtype)
    
    # Fill diagonal blocks
    for i in range(0, n, 2):
        Q[i:i+2, i:i+2] = block
    
    return Q


def make_random_orthogonal_matrix(n: int, 
                                   device: torch.device = None,
                                   dtype: torch.dtype = None,
                                   seed: int = None) -> torch.Tensor:
    """
    Generate a random orthogonal matrix via QR decomposition.
    
    Args:
        n: Matrix size
        device: Target device
        dtype: Target dtype
        seed: Optional random seed
        
    Returns:
        [n, n] random orthogonal matrix (Q @ Q^T = I)
    """
    if seed is not None:
        generator = torch.Generator(device='cpu').manual_seed(seed)
        A = torch.randn(n, n, generator=generator)
        A = A.to(device=device, dtype=dtype)
    else:
        A = torch.randn(n, n, device=device, dtype=dtype)
    
    Q, R = torch.linalg.qr(A)
    
    # Fix QR sign convention (ensure determinant +1)
    d = torch.sign(torch.diag(R))
    d[d == 0] = 1
    Q = Q @ torch.diag(d)
    
    return Q


def theta_for_target_similarity(target_sim: float) -> float:
    """
    Compute rotation angle theta to achieve target U similarity.
    
    For block rotation: similarity(U, Q@U) = cos(θ)
    So: θ = arccos(target_sim)
    
    Args:
        target_sim: Target similarity in (0, 1]
        
    Returns:
        Rotation angle in radians
    """
    assert 0 < target_sim <= 1.0, f"Target similarity must be in (0, 1], got {target_sim}"
    return math.acos(target_sim)


def compute_u_similarity(U1: torch.Tensor, U2: torch.Tensor, 
                         k: int = None,
                         method: str = "column_aligned") -> float:
    """
    Compute similarity between two U matrices from SVD.
    
    Handles SVD ambiguities:
    - Sign flips of singular vectors
    - Permutations of vectors with close singular values
    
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
        # Columns are already unit norm from SVD
        return torch.mean(torch.abs(cosines)).item()
    
    elif method == "subspace":
        # Subspace similarity: ||U1^T @ U2||_F^2 / k
        return (torch.norm(U1.T @ U2, 'fro') ** 2 / k).item()
    
    else:
        raise ValueError(f"Unknown method: {method}")


# ============================================================================ #
# V3 Perturbation: Sigma Mixing with Random Alpha
# ============================================================================ #

def perturb_sigma_mixing(
    X: torch.Tensor,
    seed: int = None,
    sim_min: float = 0.84,
    sim_max: float = 0.95,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> Tuple[torch.Tensor, dict]:
    """
    V3 Perturbation: Sigma Mixing with Random Alpha.
    
    Pipeline:
    1. Sample random params:
       - target_similarity ∈ [sim_min, sim_max]
       - alpha ∈ [alpha_min, alpha_max]
       - P_seed, B_seed
    
    2. SVD of X: X = U @ Σ @ V^T
    
    3. Sample another Gaussian B, get Σ' = svd(B).S
    
    4. Mix singular values: Σ_new = (1-α)Σ + αΣ'
       - α=0 → keep original Σ
       - α=1 → fully replace with Σ'
    
    5. Construct Q = P @ Q_block(θ) @ P^T with θ = arccos(target_sim)
       (P is random orthogonal → randomizes rotation axes)
    
    6. Perturbed: X' = (Q @ U) @ diag(Σ_new) @ (Q @ V)^T
       SAME Q applied to both U and V
    
    Properties:
    - U similarity exactly controlled via Q (equals target_similarity)
    - V similarity exactly controlled via SAME Q (equals target_similarity)
    - Σ changes smoothly based on α
    - NOT exactly Gaussian (interpolated SVs), but approximately preserves distribution
    
    Args:
        X: [M, N] Gaussian matrix (reshaped latent)
        seed: Master seed (controls all randomness)
        sim_min, sim_max: Range for random similarity
        alpha_min, alpha_max: Range for random alpha (sigma mixing)
        
    Returns:
        X': Perturbed matrix
        info: Dict with all sampled parameters and metrics
    """
    m, n = X.shape
    assert m == n, f"M ({m}) must equal N ({n}) to use same Q for U and V"
    device = X.device
    dtype = X.dtype
    
    # ---- Sample ALL params randomly from master seed ----
    rng = random.Random(seed)
    
    p_seed = rng.randint(0, 2**31 - 1)                      # P seed (single Q)
    b_seed = rng.randint(0, 2**31 - 1)                      # B seed (for Σ')
    target_similarity = round(rng.uniform(sim_min, sim_max), 4)  # sim
    alpha = round(rng.uniform(alpha_min, alpha_max), 4)     # alpha for mixing
    
    # ---- Step 1: SVD of original X ----
    U_orig, S_orig, Vh_orig = torch.linalg.svd(X, full_matrices=False)
    
    # ---- Step 2: Sample another Gaussian B, get Σ' ----
    gen_b = torch.Generator(device='cpu').manual_seed(b_seed)
    B = torch.randn(m, n, generator=gen_b).to(device=device, dtype=dtype)
    S_prime = torch.linalg.svdvals(B)  # Σ' from independent Gaussian
    
    # ---- Step 3: Mix singular values: Σ_new = (1-α)Σ + αΣ' ----
    S_new = (1 - alpha) * S_orig + alpha * S_prime
    
    # Re-sort to maintain descending order (SVD convention)
    S_new = torch.sort(S_new, descending=True).values
    
    # Ensure positive
    S_new = torch.clamp(S_new, min=1e-6)
    
    # ---- Step 4: Construct Q = P @ Q_block @ P^T (SAME for U and V) ----
    theta = theta_for_target_similarity(target_similarity)
    Q_block = make_block_rotation_matrix(n, theta, device=device, dtype=dtype)
    
    P = make_random_orthogonal_matrix(n, device=device, dtype=dtype, seed=p_seed)
    Q = P @ Q_block @ P.T
    
    # ---- Step 5: Reconstruct: X' = (Q @ U) @ diag(S_new) @ (Q @ V)^T ----
    # Note: (Q @ V)^T = V^T @ Q^T = Vh @ Q^T
    # So: X' = (Q @ U) @ diag(S_new) @ (Vh @ Q^T)
    U_new = Q @ U_orig
    Vh_new = Vh_orig @ Q.T  # This is (Q @ V)^T — SAME Q as for U
    
    X_perturbed = U_new @ torch.diag(S_new) @ Vh_new
    
    # ---- Verify U and V similarity ----
    U_out, S_out, Vh_out = torch.linalg.svd(X_perturbed, full_matrices=False)
    u_sim = compute_u_similarity(U_orig, U_out)
    v_sim = compute_u_similarity(Vh_orig.T, Vh_out.T)
    
    info = {
        "method": "sigma_mixing_v3",
        "u_similarity": u_sim,
        "v_similarity": v_sim,
        "target_similarity": target_similarity,
        "theta_rad": theta,
        "theta_deg": math.degrees(theta),
        "alpha": alpha,
        "p_seed": p_seed,
        "b_seed": b_seed,
        "sigma_orig_norm": torch.norm(S_orig).item(),
        "sigma_prime_norm": torch.norm(S_prime).item(),
        "sigma_new_norm": torch.norm(S_new).item(),
        "sigma_change": torch.norm(S_orig - S_new).item() / torch.norm(S_orig).item(),
        "original_mean": X.mean().item(),
        "original_std": X.std().item(),
        "perturbed_mean": X_perturbed.mean().item(),
        "perturbed_std": X_perturbed.std().item(),
    }
    
    return X_perturbed, info


# ============================================================================ #
# Full Pipeline: Latent Perturbation
# ============================================================================ #

def perturb_latent_v3(
    latent: torch.Tensor,
    seed: int = None,
    sim_min: float = 0.84,
    sim_max: float = 0.95,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> Tuple[torch.Tensor, dict]:
    """
    Full pipeline: Perturb a latent tensor using V3 sigma mixing.
    
    Args:
        latent: [B, 4, H, W] or [4, H, W] latent tensor
        seed: Random seed
        sim_min, sim_max: Range for random similarity
        alpha_min, alpha_max: Range for random alpha
        
    Returns:
        latent': Perturbed latent tensor
        info: Dict with metrics
    """
    # Handle batch dimension
    squeeze_output = False
    if latent.dim() == 3:
        latent = latent.unsqueeze(0)
        squeeze_output = True
    
    b, c, h, w = latent.shape
    device = latent.device
    dtype = latent.dtype
    
    # Reshape to SVD matrix form
    X = latent_to_svd_matrix(latent)
    
    # Apply perturbation
    X_perturbed, info = perturb_sigma_mixing(
        X, seed=seed,
        sim_min=sim_min, sim_max=sim_max,
        alpha_min=alpha_min, alpha_max=alpha_max,
    )
    
    # Reshape back to latent form
    latent_perturbed = svd_matrix_to_latent(X_perturbed, h, w)
    
    if squeeze_output:
        latent_perturbed = latent_perturbed.squeeze(0)
    
    return latent_perturbed, info


# ============================================================================ #
# NPNet Dataset Generation (same structure as v1)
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
    """
    seed_scores: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    prompt_texts: Dict[int, str] = {}
    
    with open(eval_csv, "r") as f:
        reader = csv.DictReader(f)
        # Auto-detect CSV type: spatial has 'binary_score', numeracy has 'is_correct'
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


def _process_one_target_v3(args_tuple):
    """
    Worker: load one .pt target, perturb N times using V3, save NPZ files.
    
    Returns (list_of_global_indices_saved, error_msg_or_None).
    """
    (pid, target_seed, latent_path, npz_dir_, num_pert, 
     base_seed, start_idx, sim_min, sim_max, alpha_min, alpha_max) = args_tuple
    
    try:
        target_latent = torch.load(latent_path, map_location="cpu", weights_only=True)
        if target_latent.dim() == 3:
            target_latent = target_latent.unsqueeze(0)
        
        target_f32 = target_latent.float()
        X_target = latent_to_svd_matrix(target_f32)
        target_np = target_latent.squeeze(0).half().numpy()
        _, _, h, w = target_f32.shape
        
        saved_indices = []
        for pert_idx in range(num_pert):
            global_idx = start_idx + pert_idx
            # Derive unique seed for this perturbation
            master_seed = base_seed + pid * 100_000 + target_seed * 1000 + pert_idx
            
            # Apply V3 perturbation (sigma mixing)
            X_perturbed, _ = perturb_sigma_mixing(
                X_target, seed=master_seed,
                sim_min=sim_min, sim_max=sim_max,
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
        
        return (saved_indices, None)
    except Exception as exc:
        return ([], f"[ERR] pid={pid} seed={target_seed}: {exc}")


def generate_npnet_dataset_v3(
    eval_csv: str,
    latents_dir: str,
    prompts_csv: str,
    output_dir: str,
    num_perturbations: int = 5,
    min_score: float = 1.0,
    seed: int = 42,
    num_workers: int = 8,
    sim_min: float = 0.84,
    sim_max: float = 0.95,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> None:
    """
    Full pipeline: eval CSV → find good seeds → perturb with V3 → save NPZ.
    
    Args:
        eval_csv: Path to eval_results_combined.csv
        latents_dir: Directory containing .pt latent files
        prompts_csv: Path to spatial prompts CSV (for reference)
        output_dir: Where to save NPZ files + JSONL
        num_perturbations: Number of perturbed inputs per good latent
        min_score: Minimum score (0-1) to consider a seed "good"
        seed: Base random seed
        num_workers: Number of parallel workers
        sim_min, sim_max: Range for random similarity
        alpha_min, alpha_max: Range for random alpha (sigma mixing)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # ── Step 1: Find good seeds ──────────────────────────────────────── #
    print(f"Finding good (prompt, seed) pairs from: {eval_csv}")
    print(f"Minimum score threshold: {min_score}")
    print(f"Perturbation: V3 Sigma Mixing")
    print(f"  Similarity range: [{sim_min}, {sim_max}]")
    print(f"  Alpha range: [{alpha_min}, {alpha_max}]")
    
    good_pairs = find_all_good_seeds(eval_csv, min_score=min_score)
    unique_pids = sorted(set(g["prompt_id"] for g in good_pairs))
    print(f"Found {len(good_pairs)} good pairs across {len(unique_pids)} unique prompts")
    
    if not good_pairs:
        print("No good pairs found! Try lowering --min_score.")
        return
    
    # ── Step 2: Index latent files ───────────────────────────────────── #
    print(f"Pre-indexing latent files from: {latents_dir}")
    latent_index: Dict[str, str] = {}
    latent_sizes: Dict[str, int] = {}
    for entry in os.scandir(latents_dir):
        if entry.is_file() and entry.name.endswith(".pt"):
            latent_index[entry.name] = entry.path
            latent_sizes[entry.name] = entry.stat().st_size
    print(f"Indexed {len(latent_index)} .pt files")
    
    # ── Step 3: Build work items ─────────────────────────────────────── #
    npz_dir = os.path.join(output_dir, "data")
    os.makedirs(npz_dir, exist_ok=True)
    
    jsonl_path = os.path.join(output_dir, "prompt_index_mapping.jsonl")
    
    work_items = []
    missing_latents = 0
    empty_latents = 0
    global_idx_counter = 0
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
        
        start_idx = global_idx_counter
        for pert_idx in range(num_perturbations):
            index_to_caption[global_idx_counter] = prompt_text
            global_idx_counter += 1
        
        work_items.append((pid, target_seed, latent_index[latent_fname], prompt_text, start_idx))
    
    print(f"Work items: {len(work_items)} (missing={missing_latents}, empty={empty_latents})")
    print(f"Pre-assigned {global_idx_counter} sequential indices")
    
    # Build args for workers
    pool_args = [
        (pid, tseed, lpath, npz_dir, num_perturbations, seed, start_idx,
         sim_min, sim_max, alpha_min, alpha_max)
        for pid, tseed, lpath, prompt_text, start_idx in work_items
    ]
    
    total_pairs = 0
    total_targets = 0
    load_errors = 0
    
    effective_workers = min(num_workers, len(pool_args))
    print(f"Generating NPZ pairs with {effective_workers} workers...")
    
    if effective_workers <= 1:
        for args_t in tqdm(pool_args, desc="Generating NPNet pairs (V3)"):
            saved_indices, err = _process_one_target_v3(args_t)
            if err:
                tqdm.write(err)
                load_errors += 1
            else:
                total_targets += 1
                total_pairs += len(saved_indices)
    else:
        with mp.Pool(processes=effective_workers) as pool:
            for saved_indices, err in tqdm(
                pool.imap_unordered(_process_one_target_v3, pool_args, chunksize=64),
                total=len(pool_args),
                desc=f"Generating NPNet pairs V3 ({effective_workers}w)",
            ):
                if err:
                    tqdm.write(err)
                    load_errors += 1
                else:
                    total_targets += 1
                    total_pairs += len(saved_indices)
    
    # ── Step 4: Write JSONL ──────────────────────────────────────────── #
    with open(jsonl_path, "w") as f:
        for idx in range(global_idx_counter):
            if idx in index_to_caption:
                entry = {"index": idx, "caption": index_to_caption[idx]}
                f.write(json.dumps(entry) + "\n")
    print(f"JSONL saved: {jsonl_path} ({global_idx_counter} entries)")
    
    # ── Step 5: Save summary ─────────────────────────────────────────── #
    summary = {
        "version": "v3",
        "perturbation_method": "sigma_mixing",
        "sim_range": [sim_min, sim_max],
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
        "total_targets_loaded": total_targets,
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
    print(f"NPNet Dataset Generation Complete (V3)")
    print(f"{'='*60}")
    print(f"Method:                    Sigma Mixing")
    print(f"Similarity range:          [{sim_min}, {sim_max}]")
    print(f"Alpha range:               [{alpha_min}, {alpha_max}]")
    print(f"Good (prompt, seed) pairs: {len(good_pairs)}")
    print(f"Targets loaded:            {total_targets}")
    print(f"Perturbations/target:      {num_perturbations}")
    print(f"Total NPZ pairs:           {total_pairs}")
    print(f"NPZ directory:             {npz_dir}")
    print(f"Prompt JSONL:              {jsonl_path}")
    print(f"{'='*60}")


# ============================================================================ #
# Demo / Verification
# ============================================================================ #

def demo_v3():
    """Demonstrate V3 sigma mixing perturbation."""
    print("=" * 80)
    print("DEMO: Gaussian Perturbation V3 — Sigma Mixing")
    print("=" * 80)
    
    # Create random Gaussian latent (SDXL size: [1, 4, 128, 128])
    torch.manual_seed(42)
    latent = torch.randn(1, 4, 128, 128)
    
    print(f"\nOriginal latent shape: {latent.shape}")
    print(f"Original mean: {latent.mean():.6f}, std: {latent.std():.6f}")
    
    X = latent_to_svd_matrix(latent)
    print(f"SVD matrix shape: {X.shape}")
    
    U_orig, S_orig, _ = torch.linalg.svd(X, full_matrices=False)
    print(f"Original Σ: norm={torch.norm(S_orig):.2f}, min={S_orig.min():.4f}, max={S_orig.max():.4f}")
    
    print("\n" + "-" * 80)
    print("V3 Perturbation: Σ_new = (1-α)Σ + αΣ'")
    print("  - Similarity randomly sampled from [0.84, 0.95]")
    print("  - Alpha randomly sampled from [0.0, 1.0]")
    print("  - P, R are random orthogonal matrices")
    print("-" * 80)
    
    # Run multiple seeds to show randomization
    for seed in range(10):
        X_pert, info = perturb_sigma_mixing(X.clone(), seed=seed)
        latent_pert = svd_matrix_to_latent(X_pert, 128, 128)
        
        print(f"\n  seed={seed}")
        print(f"    target_sim={info['target_similarity']:.4f}, alpha={info['alpha']:.4f}")
        print(f"    U-sim (actual): {info['u_similarity']:.4f}")
        print(f"    Σ change ratio: {info['sigma_change']:.4f}")
        print(f"    Output mean: {info['perturbed_mean']:.4f}, std: {info['perturbed_std']:.4f}")
    
    print("\n" + "-" * 80)
    print("Effect of alpha on sigma change (fixed similarity=0.90):")
    print("-" * 80)
    
    # Show effect of different alphas
    for alpha in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        X_pert, info = perturb_sigma_mixing(
            X.clone(), seed=42,
            sim_min=0.90, sim_max=0.90,  # Fixed similarity
            alpha_min=alpha, alpha_max=alpha,  # Fixed alpha
        )
        print(f"  α={alpha:.1f}: Σ_change={info['sigma_change']:.4f}, "
              f"mean={info['perturbed_mean']:.4f}, std={info['perturbed_std']:.4f}")


def verify_gaussianity(A: torch.Tensor, name: str = "A") -> dict:
    """Verify Gaussianity of a matrix."""
    x_flat = A.flatten().cpu().numpy()
    
    mean = np.mean(x_flat)
    std = np.std(x_flat)
    x_centered = x_flat - mean
    skew = np.mean(x_centered**3) / (std**3)
    kurtosis = np.mean(x_centered**4) / (std**4) - 3
    
    try:
        from scipy import stats as sp_stats
        ks_stat, ks_pval = sp_stats.kstest(x_flat, 'norm')
        has_scipy = True
    except ImportError:
        ks_stat, ks_pval = np.nan, np.nan
        has_scipy = False
    
    if has_scipy:
        is_gaussian = ks_pval > 0.01
    else:
        is_gaussian = (abs(mean) < 0.1 and 
                       0.9 < std < 1.1 and 
                       abs(skew) < 0.5 and 
                       abs(kurtosis) < 1.0)
    
    return {
        "name": name,
        "mean": mean,
        "std": std,
        "skew": skew,
        "kurtosis": kurtosis,
        "ks_stat": ks_stat,
        "ks_pval": ks_pval,
        "is_gaussian": is_gaussian,
    }


# ============================================================================ #
# Main CLI
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(
        description="Gaussian Latent Perturbation V3 — Sigma Mixing with Random Alpha"
    )
    
    # Mode
    parser.add_argument("--mode", type=str, default="demo",
                        choices=["demo", "generate_dataset", "verify"],
                        help="Mode: demo, generate_dataset, verify")
    
    # Paths
    parser.add_argument("--latent_dir", type=str, default=None,
                        help="Input directory containing .pt latent files")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for training pairs")
    
    # Perturbation config
    parser.add_argument("--sim_min", type=float, default=0.84,
                        help="Min similarity for random sampling")
    parser.add_argument("--sim_max", type=float, default=0.95,
                        help="Max similarity for random sampling")
    parser.add_argument("--alpha_min", type=float, default=0.0,
                        help="Min alpha for sigma mixing")
    parser.add_argument("--alpha_max", type=float, default=1.0,
                        help="Max alpha for sigma mixing")
    parser.add_argument("--num_perturbations", type=int, default=5,
                        help="Number of perturbations per latent")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    # Dataset generation
    parser.add_argument("--eval_csv", type=str, default=None,
                        help="Path to eval results CSV")
    parser.add_argument("--prompts_csv", type=str, default=None,
                        help="Path to prompts CSV (optional)")
    parser.add_argument("--min_score", type=float, default=1.0,
                        help="Minimum score to consider a seed 'good'")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of parallel workers")
    
    args = parser.parse_args()
    
    if args.mode == "demo":
        demo_v3()
    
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
        
        generate_npnet_dataset_v3(
            eval_csv=args.eval_csv,
            latents_dir=args.latent_dir,
            prompts_csv=args.prompts_csv or "",
            output_dir=args.output_dir,
            num_perturbations=args.num_perturbations,
            min_score=args.min_score,
            seed=args.seed,
            num_workers=args.num_workers,
            sim_min=args.sim_min,
            sim_max=args.sim_max,
            alpha_min=args.alpha_min,
            alpha_max=args.alpha_max,
        )
    
    elif args.mode == "verify":
        if args.latent_dir is None:
            print("Error: --latent_dir required for verify mode")
            return
        
        print("Verifying V3 perturbations...")
        torch.manual_seed(args.seed)
        
        latent_files = list(Path(args.latent_dir).glob("*.pt"))[:5]
        
        for lf in latent_files:
            data = torch.load(lf, map_location="cpu", weights_only=True)
            if isinstance(data, torch.Tensor):
                latent = data
            elif isinstance(data, dict):
                latent = data.get("original", data.get("latent", None))
            else:
                continue
            
            if latent is None:
                continue
            
            if latent.dim() == 3:
                latent = latent.unsqueeze(0)
            
            X = latent_to_svd_matrix(latent.float())
            
            # Test V3
            X_pert, info = perturb_sigma_mixing(X, seed=42)
            
            g_orig = verify_gaussianity(X, "original")
            g_pert = verify_gaussianity(X_pert, "perturbed")
            
            print(f"\n{lf.name}:")
            print(f"  Original:  mean={g_orig['mean']:.4f}, std={g_orig['std']:.4f}, "
                  f"ks_p={g_orig['ks_pval']:.4f}")
            print(f"  Perturbed: mean={g_pert['mean']:.4f}, std={g_pert['std']:.4f}, "
                  f"ks_p={g_pert['ks_pval']:.4f}")
            print(f"  U-sim={info['u_similarity']:.4f}, alpha={info['alpha']:.4f}, "
                  f"Σ_change={info['sigma_change']:.4f}")


if __name__ == "__main__":
    main()
