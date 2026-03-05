#!/usr/bin/env python3
"""
Random Orthogonal U+V Perturbation for NPNet Training Data
===========================================================

Perturbation strategy: change BOTH U (left singular vectors) AND V (right
singular vectors) via controlled orthogonal rotations with the SAME
target similarity, keeping sigma (singular values) EXACTLY the same.

Mathematical formulation:
    X  = U  @ diag(S) @ Vh          (SVD of original noise)
    X' = Q @ X @ Q^T                (SAME Q on both sides)
       = (Q @ U) @ diag(S) @ (Q @ V)^T

    where  Q is a CONTROLLED orthogonal rotation:
        Q = P @ Q_block(theta) @ P^T             (N×N)
        theta = arccos(target_similarity)
        target_similarity ~ Uniform(0.85, 0.95)
        P = random orthogonal matrix

Properties:
    - S is IDENTICAL (singular values unchanged)
    - U' = Q @ U  with U-similarity ≈ target_similarity ∈ [0.85, 0.95]
    - V' = Q @ V  with V-similarity ≈ target_similarity ∈ [0.85, 0.95]
    - U-similarity = V-similarity exactly (SAME Q applied to both)
    - X' is exactly Gaussian N(0,1) (orthogonal transforms preserve Gaussianity)
    - ||X'||_F = ||X||_F  (Frobenius norm preserved)
    - mean(X') ≈ 0, std(X') ≈ 1

Usage:
    # Generate dataset (from eval CSV → NPZ files for NPNet training)
    python random_orthogonal_u_perturbation.py \\
        --mode generate_dataset \\
        --eval_csv /path/to/eval_results_combined.csv \\
        --latent_dir /path/to/latents \\
        --output_dir /path/to/output \\
        --num_perturbations 5 \\
        --min_score 1.0

    # Demo / verification
    python random_orthogonal_u_perturbation.py --mode demo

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
import multiprocessing as mp
from pathlib import Path
from typing import Tuple, Optional, List, Dict
from collections import defaultdict

import numpy as np
import torch
import einops
from tqdm import tqdm

# Add repo root for imports
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)


# ============================================================================ #
# Core Reshape Functions (following Golden Noise paper)
# ============================================================================ #

def latent_to_svd_matrix(latent: torch.Tensor) -> torch.Tensor:
    """
    Reshape latent tensor to 2D matrix for SVD.
    [B, 4, H, W]  →  [B, 2H, 2W]   (or without batch dim)
    """
    if latent.dim() == 3:
        latent = latent.unsqueeze(0)
    matrix = einops.rearrange(latent, "b (a c) h w -> b (a h) (c w)", a=2, c=2)
    return matrix.squeeze(0) if matrix.shape[0] == 1 else matrix


def svd_matrix_to_latent(matrix: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """
    Reshape 2D matrix back to latent tensor.
    [B, 2H, 2W]  →  [B, 4, H, W]   (or without batch dim)
    """
    if matrix.dim() == 2:
        matrix = matrix.unsqueeze(0)
    latent = einops.rearrange(matrix, "b (a h) (c w) -> b (a c) h w", a=2, c=2, h=h, w=w)
    return latent.squeeze(0) if latent.shape[0] == 1 else latent


# ============================================================================ #
# Orthogonal Matrix Generation
# ============================================================================ #

def make_block_rotation_matrix(
    n: int,
    theta: float,
    device: torch.device = None,
    dtype: torch.dtype = None,
) -> torch.Tensor:
    """
    Create a block-diagonal rotation matrix with 2x2 rotation blocks.

    Each 2x2 block rotates by angle theta:
        [[cos(theta), -sin(theta)],
         [sin(theta),  cos(theta)]]

    For this matrix Q:  similarity(U, Q @ U) = cos(theta)
    So theta = arccos(target_similarity) gives exact control.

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
    block = torch.tensor([[c, -s], [s, c]], device=device, dtype=dtype)

    for i in range(0, n, 2):
        Q[i:i+2, i:i+2] = block

    return Q


def make_controlled_orthogonal_matrix(
    n: int,
    target_similarity: float,
    device: torch.device = None,
    dtype: torch.dtype = None,
    seed: int = None,
) -> torch.Tensor:
    """
    Create a controlled orthogonal matrix Q' that achieves a specific
    U-similarity when applied as U' = Q' @ U.

    Construction:  Q' = P @ Q_block(theta) @ P^T

    Where:
        - Q_block is a deterministic block rotation with theta = arccos(target_sim)
        - P is a random orthogonal matrix (randomizes rotation axes)
        - P @ Q @ P^T has the SAME eigenvalues as Q → same U-similarity

    Args:
        n: Matrix size (must be even)
        target_similarity: Desired U-similarity in (0, 1]
        device: Target device
        dtype: Target dtype
        seed: Random seed for P generation

    Returns:
        [n, n] orthogonal matrix achieving ~target_similarity
    """
    import math
    theta = math.acos(max(min(target_similarity, 1.0), 0.0))
    Q_block = make_block_rotation_matrix(n, theta, device=device, dtype=dtype)
    P = make_random_orthogonal_matrix(n, device=device, dtype=dtype, seed=seed)
    return P @ Q_block @ P.T


def make_random_orthogonal_matrix(
    n: int,
    device: torch.device = None,
    dtype: torch.dtype = None,
    seed: int = None,
) -> torch.Tensor:
    """
    Generate a random orthogonal matrix via QR decomposition of a random
    Gaussian matrix.  Q @ Q^T = I guaranteed.

    Args:
        n: Matrix size (n × n)
        device: Target device
        dtype: Target dtype
        seed: Optional random seed for reproducibility

    Returns:
        [n, n] random orthogonal matrix
    """
    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        A = torch.randn(n, n, generator=gen)
    else:
        A = torch.randn(n, n)

    A = A.to(device=device, dtype=dtype)
    Q, R = torch.linalg.qr(A)

    # Fix QR sign ambiguity → determinant +1
    d = torch.sign(torch.diag(R))
    d[d == 0] = 1
    Q = Q @ torch.diag(d)

    return Q


# ============================================================================ #
# U-Similarity Measurement
# ============================================================================ #

def compute_u_similarity(
    U1: torch.Tensor,
    U2: torch.Tensor,
    k: int = None,
) -> float:
    """
    Column-aligned cosine similarity between two U matrices.
    Handles SVD sign ambiguity by sign-aligning each column pair.

    Args:
        U1, U2: [M, K] left singular vector matrices
        k: Number of top columns to compare (None = all)

    Returns:
        Similarity in [0, 1]  (1 = identical subspace, 0 = orthogonal)
    """
    if k is None:
        k = min(U1.shape[1], U2.shape[1])

    U1 = U1[:, :k].clone()
    U2 = U2[:, :k].clone()

    # Sign-align each column
    dot_products = torch.sum(U1 * U2, dim=0)          # [k]
    signs = torch.sign(dot_products)
    signs[signs == 0] = 1
    U2_aligned = U2 * signs

    cosines = torch.sum(U1 * U2_aligned, dim=0)       # [k], already unit-norm
    return torch.mean(torch.abs(cosines)).item()


# ============================================================================ #
# Core Perturbation: Controlled Orthogonal on U AND V (Σ unchanged)
# ============================================================================ #

def perturb_controlled_orthogonal_u(
    X: torch.Tensor,
    seed: int = None,
    sim_low: float = 0.85,
    sim_high: float = 0.95,
) -> Tuple[torch.Tensor, dict]:
    """
    Perturb a Gaussian matrix by applying CONTROLLED orthogonal rotations
    to BOTH the LEFT (U) and RIGHT (V) singular vectors.
    Singular values are UNCHANGED.

    Procedure:
        1. Sample target_similarity ~ Uniform(sim_low, sim_high)
        2. Build Q = P @ Q_block(arccos(target_sim)) @ P^T  (N×N)
           where P is a random orthogonal (SAME Q used for both U and V)
        3. X' = Q @ X @ Q^T

    This is equivalent to:
        SVD(X)  = U  @ diag(S) @ V^T
        SVD(X') = (Q @ U) @ diag(S) @ (Q @ V)^T
        =>  U' = Q @ U  (same target_similarity)
            V' = Q @ V  (same target_similarity, SAME rotation direction)
            S' = S  (identical)

    Properties:
        - Singular values S are EXACTLY preserved
        - U similarity is CONTROLLED: ~Uniform(sim_low, sim_high)
        - V similarity is CONTROLLED with the SAME Q matrix
        - U-mean = V-mean exactly (same rotation applied to both)
        - X' is exactly Gaussian N(0, 1)
        - Frobenius norm is preserved

    Args:
        X: [M, N] Gaussian matrix (2D, already reshaped from latent)
        seed: Master random seed (determines similarity & P)
        sim_low: Lower bound of similarity range (default 0.85)
        sim_high: Upper bound of similarity range (default 0.95)

    Returns:
        X_perturbed: [M, N] perturbed matrix (same shape)
        info: dict with diagnostics
    """
    import random as pyrandom
    m, n = X.shape
    assert m == n, f"M ({m}) must equal N ({n}) to use same Q for U and V"

    # ── Sample target similarity from [sim_low, sim_high] ──
    rng = pyrandom.Random(seed)
    target_similarity = round(rng.uniform(sim_low, sim_high), 6)
    p_seed = rng.randint(0, 2**31)

    # ── Build ONE controlled orthogonal Q (N×N) for BOTH U and V ──
    Q = make_controlled_orthogonal_matrix(
        n,
        target_similarity=target_similarity,
        device=X.device,
        dtype=X.dtype,
        seed=p_seed,
    )

    # Apply: X' = Q @ X @ Q^T
    #   => U' = Q @ U, S' = S (unchanged), V' = Q @ V (SAME Q)
    X_perturbed = Q @ X @ Q.T

    # ── Verification ──
    U_orig, S_orig, Vh_orig = torch.linalg.svd(X, full_matrices=False)
    U_pert, S_pert, Vh_pert = torch.linalg.svd(X_perturbed, full_matrices=False)

    u_sim = compute_u_similarity(U_orig, U_pert)
    v_sim = compute_u_similarity(Vh_orig.T, Vh_pert.T)  # V = Vh^T
    sigma_diff = torch.norm(S_orig - S_pert).item() / (torch.norm(S_orig).item() + 1e-12)

    info = {
        "method": "controlled_orthogonal_u_and_v",
        "u_similarity": u_sim,
        "v_similarity": v_sim,
        "target_similarity": target_similarity,
        "sigma_relative_change": sigma_diff,
        "sigma_max_abs_diff": (S_orig - S_pert).abs().max().item(),
        "frobenius_ratio": torch.norm(X_perturbed).item() / (torch.norm(X).item() + 1e-12),
        "original_mean": X.mean().item(),
        "original_std": X.std().item(),
        "perturbed_mean": X_perturbed.mean().item(),
        "perturbed_std": X_perturbed.std().item(),
        "q_seed": seed,
        "p_seed": p_seed,
    }

    return X_perturbed, info


def perturb_latent_controlled_orthogonal_u(
    latent: torch.Tensor,
    seed: int = None,
    sim_low: float = 0.85,
    sim_high: float = 0.95,
) -> Tuple[torch.Tensor, dict]:
    """
    Full pipeline: latent [4, H, W] -> reshape -> controlled-orthogonal-U-and-V perturbation -> reshape back.

    U and V similarity are both randomly sampled from [sim_low, sim_high]
    with the SAME target value. Sigma (singular values) is UNCHANGED.

    Args:
        latent: [B, 4, H, W] or [4, H, W]
        seed: Random seed
        sim_low: Lower bound of similarity range
        sim_high: Upper bound of similarity range

    Returns:
        latent_perturbed: same shape as input
        info: dict with diagnostics
    """
    squeeze = False
    if latent.dim() == 3:
        latent = latent.unsqueeze(0)
        squeeze = True

    _, _, h, w = latent.shape

    X = latent_to_svd_matrix(latent)
    X_pert, info = perturb_controlled_orthogonal_u(X, seed=seed,
                                                    sim_low=sim_low,
                                                    sim_high=sim_high)
    latent_pert = svd_matrix_to_latent(X_pert, h, w)

    if squeeze:
        latent_pert = latent_pert.squeeze(0)

    return latent_pert, info


# ============================================================================ #
# Filename helpers (must match generate_spatial_seeds.py exactly)
# ============================================================================ #

def _sanitize_prompt(prompt: str, max_len: int = 60) -> str:
    slug = prompt.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug[:max_len].rstrip("_")


def build_latent_filename(prompt: str, prompt_id: int, seed: int) -> str:
    slug = _sanitize_prompt(prompt, max_len=60)
    return f"{slug}_{prompt_id}_{seed}"


# ============================================================================ #
# Find good (prompt, seed) pairs from eval CSV
# ============================================================================ #

def find_all_good_seeds(
    eval_csv: str,
    min_score: float = 1.0,
) -> List[Dict]:
    """
    Every (prompt_id, seed) with average binary_score >= min_score.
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


# ============================================================================ #
# Worker for parallel NPZ generation
# ============================================================================ #

def _process_one_target(args_tuple):
    """
    Worker: load one target .pt, generate N perturbations using
    random-orthogonal-U (sigma unchanged), save as NPZ.

    Each perturbation is identified by a global_index used as:
      - filename: {global_index}.npz
      - arr_2 value: global_index

    Resume-safe: existing NPZ files are skipped.

    Returns (list_of_indices, num_skipped, error_or_None).
    """
    pid, target_seed, latent_path, npz_dir_, num_pert, base_seed, start_idx = args_tuple

    try:
        # ── Check which perturbations still need generating ────────── #
        needed = []
        skipped = 0
        for pert_idx in range(num_pert):
            gidx = start_idx + pert_idx
            if os.path.isfile(os.path.join(npz_dir_, f"{gidx}.npz")):
                skipped += 1
            else:
                needed.append((pert_idx, gidx))

        if not needed:
            return ([start_idx + i for i in range(num_pert)], skipped, None)

        # ── Load target latent ────────────────────────────────────── #
        target_latent = torch.load(latent_path, map_location="cpu",
                                   weights_only=True)
        if target_latent.dim() == 3:
            target_latent = target_latent.unsqueeze(0)

        target_f32 = target_latent.float()
        _, _, h, w = target_f32.shape

        # Reshape once (reused for every perturbation)
        X_target = latent_to_svd_matrix(target_f32)         # [2H, 2W]
        target_np = target_latent.squeeze(0).half().numpy()  # arr_1

        saved_indices = []
        for pert_idx, gidx in needed:
            # Deterministic seed per perturbation
            master_seed = base_seed + pid * 100_000 + target_seed * 1_000 + pert_idx

            # ── Controlled orthogonal on U AND V (sigma unchanged) ── #
            # Sample similarity ~ Uniform(0.85, 0.95), build SAME Q for both
            import random as pyrandom
            rng = pyrandom.Random(master_seed)
            target_sim = round(rng.uniform(0.85, 0.95), 6)
            p_seed = rng.randint(0, 2**31)

            n_dim = X_target.shape[0]  # M == N == 256

            Q = make_controlled_orthogonal_matrix(
                n_dim,
                target_similarity=target_sim,
                device=X_target.device,
                dtype=X_target.dtype,
                seed=p_seed,
            )
            X_pert = Q @ X_target @ Q.T                     # U and V change by SAME Q, S same

            perturbed_latent = svd_matrix_to_latent(X_pert, h, w)
            arr_0 = perturbed_latent.squeeze(0).half().numpy()  # input noise
            arr_1 = target_np                                   # target noise
            arr_2 = np.array(gidx)                              # index

            np.savez(os.path.join(npz_dir_, f"{gidx}.npz"), arr_0, arr_1, arr_2)
            saved_indices.append(gidx)

        existing_indices = [start_idx + i for i in range(num_pert)
                           if (i, start_idx + i) not in set(needed)]
        return (saved_indices + existing_indices, skipped, None)

    except Exception as exc:
        return ([], 0, f"[ERR] pid={pid} seed={target_seed}: {exc}")


# ============================================================================ #
# Dataset Generation Pipeline
# ============================================================================ #

def generate_npnet_dataset(
    eval_csv: str,
    latents_dir: str,
    prompts_csv: str,
    output_dir: str,
    num_perturbations: int = 5,
    min_score: float = 1.0,
    seed: int = 42,
    num_workers: int = 8,
) -> None:
    """
    eval CSV  →  find ALL good (prompt, seed)  →  perturb with random-orthogonal-U
    (sigma stays the same)  →  save NPZ + JSONL.

    Output format (same as existing pipeline, compatible with NoiseDataset):
        NPZ:  arr_0 = perturbed input noise, arr_1 = target noise, arr_2 = index
        JSONL: {"index": N, "caption": "..."}
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Find good pairs ─────────────────────────────────────────────── #
    print(f"Finding good (prompt, seed) pairs from: {eval_csv}")
    print(f"Min score threshold: {min_score}")
    good_pairs = find_all_good_seeds(eval_csv, min_score=min_score)
    unique_pids = sorted(set(g["prompt_id"] for g in good_pairs))
    print(f"Found {len(good_pairs)} good pairs across {len(unique_pids)} prompts")

    if not good_pairs:
        print("No good pairs found!  Try lowering --min_score.")
        return

    # ── 2. Pre-index latent files ──────────────────────────────────────── #
    print(f"Indexing latents from: {latents_dir}")
    latent_index: Dict[str, str] = {}
    latent_sizes: Dict[str, int] = {}
    for entry in os.scandir(latents_dir):
        if entry.is_file() and entry.name.endswith(".pt"):
            latent_index[entry.name] = entry.path
            latent_sizes[entry.name] = entry.stat().st_size
    print(f"Indexed {len(latent_index)} .pt files")

    # ── 3. Build work items & pre-assign indices ───────────────────────── #
    npz_dir = os.path.join(output_dir, "data")
    os.makedirs(npz_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, "prompt_index_mapping.jsonl")

    work_items = []
    missing = 0
    empty = 0
    gidx = 0
    index_to_caption: Dict[int, str] = {}

    for g in good_pairs:
        pid = g["prompt_id"]
        tseed = g["seed"]
        prompt = g["prompt"]
        fname = f"{build_latent_filename(prompt, pid, tseed)}.pt"

        if fname not in latent_index:
            missing += 1
            continue
        if latent_sizes[fname] == 0:
            empty += 1
            continue

        for i in range(num_perturbations):
            index_to_caption[gidx + i] = prompt
        work_items.append((pid, tseed, latent_index[fname], prompt, gidx))
        gidx += num_perturbations

    total_indices = gidx
    print(f"Work items: {len(work_items)}  (missing={missing}, empty={empty})")
    print(f"Total NPZ indices: {total_indices}")

    # ── 4. Resume check ────────────────────────────────────────────────── #
    existing_npzs = sum(1 for e in os.scandir(npz_dir)
                        if e.is_file() and e.name.endswith(".npz")) \
                    if os.path.isdir(npz_dir) else 0
    if existing_npzs:
        print(f"[RESUME] {existing_npzs:,} existing NPZ files — will skip them")

    # ── 5. Generate ────────────────────────────────────────────────────── #
    pool_args = [
        (pid, tseed, lpath, npz_dir, num_perturbations, seed, sidx)
        for pid, tseed, lpath, _prompt, sidx in work_items
    ]

    total_pairs = 0
    total_targets = 0
    load_errors = 0
    total_skipped = 0

    eff_workers = min(num_workers, len(pool_args))
    print(f"Generating with {eff_workers} workers  "
          f"(perturbation = random-orthogonal-U+V, sigma UNCHANGED) ...")

    if eff_workers <= 1:
        for args_t in tqdm(pool_args, desc="Gen NPZ (ortho-U)"):
            idxs, sk, err = _process_one_target(args_t)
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
                pool.imap_unordered(_process_one_target, pool_args, chunksize=64),
                total=len(pool_args),
                desc=f"Gen NPZ (ortho-U, {eff_workers}w)",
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

    # ── 6. Write JSONL ─────────────────────────────────────────────────── #
    with open(jsonl_path, "w") as f:
        for idx in range(total_indices):
            if idx in index_to_caption:
                f.write(json.dumps({"index": idx,
                                    "caption": index_to_caption[idx]}) + "\n")
    print(f"JSONL saved: {jsonl_path}  ({total_indices} entries)")

    # ── 7. Summary ─────────────────────────────────────────────────────── #
    summary = {
        "perturbation_method": "controlled_orthogonal_u_and_v",
        "sigma_changed": False,
        "u_similarity_range": [0.85, 0.95],
        "v_similarity_range": [0.85, 0.95],
        "description": "Both U and V singular vectors are perturbed via "
                       "the SAME controlled orthogonal Q. "
                       "X' = Q @ X @ Q^T. "
                       "Sigma (singular values) are EXACTLY preserved. "
                       "U and V similarity randomly sampled from [0.85, 0.95] (same target, same Q).",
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
        "missing_latents": missing,
        "empty_latents": empty + load_errors,
        "total_npz_pairs": total_pairs,
        "npz_dir": npz_dir,
        "jsonl_path": jsonl_path,
    }
    summary_path = os.path.join(output_dir, "generation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"NPNet Dataset Generation Complete")
    print(f"  Method: controlled_orthogonal_u_and_v  (sigma UNCHANGED)")
    print(f"  U-similarity: random from [0.85, 0.95]")
    print(f"  V-similarity: SAME target as U")
    print(f"{'='*60}")
    print(f"Good (prompt, seed) pairs: {len(good_pairs)}")
    print(f"Unique prompts:            {len(unique_pids)}")
    print(f"Targets loaded:            {total_targets}")
    print(f"Missing latents:           {missing}")
    print(f"Empty/corrupt:             {empty + load_errors}")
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
    """
    Demonstrate controlled-orthogonal-U perturbation: sigma preserved,
    U-similarity in [0.85, 0.95], Gaussianity maintained.
    """
    print("=" * 70)
    print("DEMO: Controlled Orthogonal U+V Perturbation  (sigma unchanged)")
    print("  U-similarity ~ Uniform(0.85, 0.95),  V-similarity = SAME target")
    print("  Sigma IDENTICAL")
    print("=" * 70)

    torch.manual_seed(42)
    latent = torch.randn(1, 4, 128, 128)
    print(f"\nOriginal latent:  shape={list(latent.shape)}")
    print(f"  mean={latent.mean():.6f}  std={latent.std():.6f}")

    X = latent_to_svd_matrix(latent)
    U_orig, S_orig, Vh_orig = torch.linalg.svd(X, full_matrices=False)
    print(f"\nSVD matrix shape: {list(X.shape)}")
    print(f"  S[:5] = {[round(v, 2) for v in S_orig[:5].tolist()]}")

    print(f"\n" + "-"*80)
    print(f"Running 5 perturbations with different seeds:")
    print(f"  (similarity randomly sampled from [0.85, 0.95] per seed)\n")
    print(f"{'Seed':>6s}  {'Target':>7s}  {'U-sim':>7s}  {'V-sim':>7s}  {'S rel-d':>10s}  "
          f"{'mean':>8s}  {'std':>8s}  {'Frob ratio':>10s}")
    print("-"*80)

    for s in [0, 1, 42, 123, 9999]:
        lat_pert, info = perturb_latent_controlled_orthogonal_u(latent.clone(), seed=s)
        print(f"{s:6d}  {info['target_similarity']:7.4f}  {info['u_similarity']:7.4f}  "
              f"{info['v_similarity']:7.4f}  "
              f"{info['sigma_relative_change']:10.2e}  "
              f"{info['perturbed_mean']:8.5f}  "
              f"{info['perturbed_std']:8.5f}  "
              f"{info['frobenius_ratio']:10.6f}")

    X_pert = latent_to_svd_matrix(lat_pert)
    U_pert, S_pert, Vh_pert = torch.linalg.svd(X_pert, full_matrices=False)

    print(f"\n" + "-"*80)
    print(f"Detailed verification (seed=9999):")
    print(f"  Target similarity:           {info['target_similarity']:.4f}")
    print(f"  Achieved U-similarity:       {info['u_similarity']:.4f}")
    print(f"  Achieved V-similarity:       {info['v_similarity']:.4f}")
    print(f"  U-V difference (should ≈0):  {abs(info['u_similarity'] - info['v_similarity']):.6f}")
    print(f"  S_orig[:5] = {[round(v, 2) for v in S_orig[:5].tolist()]}")
    print(f"  S_pert[:5] = {[round(v, 2) for v in S_pert[:5].tolist()]}")
    print(f"  S diff (should be ~0):       {torch.norm(S_orig - S_pert).item():.2e}")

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

    print(f"\n{'='*70}")
    print("Summary:")
    print("  - Sigma EXACTLY preserved (relative change ~1e-7 = float32 noise)")
    print("  - U-similarity CONTROLLED: randomly sampled from [0.85, 0.95]")
    print("  - V-similarity CONTROLLED: SAME target as U")
    print("  - U-mean ≈ V-mean (verified above)")
    print("  - Gaussianity maintained (mean~0, std~1)")
    print("=" * 70)


# ============================================================================ #
# CLI
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(
        description="Random Orthogonal U+V Perturbation — sigma unchanged, U and V rotated with same target similarity"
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
    parser.add_argument("--num_perturbations", type=int, default=5,
                        help="Number of perturbations per good (prompt, seed)")
    parser.add_argument("--min_score", type=float, default=1.0,
                        help="Min average binary_score to qualify as 'good' (0-1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Parallel workers")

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

        generate_npnet_dataset(
            eval_csv=args.eval_csv,
            latents_dir=args.latent_dir,
            prompts_csv=args.prompts_csv or "",
            output_dir=args.output_dir,
            num_perturbations=args.num_perturbations,
            min_score=args.min_score,
            seed=args.seed,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
