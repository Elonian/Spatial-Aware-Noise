#!/usr/bin/env python3
"""
Gaussian-Preserving Latent Perturbation Block-Only — WITHOUT Random P
=====================================================================

This is a variant of gaussian_preserving_perturbation.py with ONE key change:
    - The random orthogonal matrix P is REMOVED from all methods.
    - Instead of    Q = P @ Q_block(θ) @ P^T   (randomized rotation axes),
      we use        Q = Q_block(θ)              (canonical block rotation).

Original (with P):
    - P randomizes WHICH directions are rotated  → different P = different axes
    - Same similarity, but infinite variety of rotation "directions"
    - "fully_random" method: sim, P, epsilon, sv_percent ALL random

Block-Only (this file):
    - Rotation is DETERMINISTIC given the target_similarity
    - Only the MAGNITUDE (θ) varies; the rotation AXES are fixed canonical pairs
    - Given the same target_sim, the Q is always the same
    - Variety comes ONLY from the similarity value, SV perturbation, and alpha

All perturbation methods are adapted:
    - perturb_controlled_u_block_only:           Q_block only, no P
    - perturb_controlled_u_with_epsilon_block_only: Q_block + SV perturbation, no P
    - perturb_fully_random_block_only:           all random EXCEPT P (no P)

The dataset generation uses perturb_fully_random_block_only().

Usage:
    python gaussian_preserving_perturbation_block_only.py --mode demo

    python gaussian_preserving_perturbation_block_only.py --mode generate_dataset \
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
import multiprocessing as mp
from pathlib import Path
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass
from collections import defaultdict

import numpy as np
import torch
import einops
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)


# ============================================================================ #
# Configuration
# ============================================================================ #

@dataclass
class PerturbationConfigBlockOnly:
    """Configuration for block-only perturbation generation"""
    latent_channels: int = 4
    latent_size: int = 128
    u_similarity_target: float = 0.90
    u_similarity_min: float = 0.85
    perturbation_type: str = "controlled_u"
    num_perturbations: int = 5
    seed: int = 42


# ============================================================================ #
# Core Mathematical Functions
# ============================================================================ #

def latent_to_svd_matrix(latent: torch.Tensor) -> torch.Tensor:
    """[B, 4, H, W] → [B, 2H, 2W]"""
    if latent.dim() == 3:
        latent = latent.unsqueeze(0)
    matrix = einops.rearrange(latent, "b (a c) h w -> b (a h) (c w)", a=2, c=2)
    return matrix.squeeze(0) if matrix.shape[0] == 1 else matrix


def svd_matrix_to_latent(matrix: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """[B, 2H, 2W] → [B, 4, H, W]"""
    if matrix.dim() == 2:
        matrix = matrix.unsqueeze(0)
    latent = einops.rearrange(matrix, "b (a h) (c w) -> b (a c) h w", a=2, c=2, h=h, w=w)
    return latent.squeeze(0) if latent.shape[0] == 1 else latent


def make_block_rotation_matrix(n: int, theta: float,
                                device: torch.device = None,
                                dtype: torch.dtype = None) -> torch.Tensor:
    """
    Create block-diagonal rotation matrix with 2x2 rotation blocks.
    Each pair (0-1, 2-3, ...) rotates by angle theta.
    similarity(U, Q_block @ U) = cos(θ)

    In this block-only variant, Q_block IS the final rotation (no P conjugation).
    """
    assert n % 2 == 0, f"Matrix size must be even, got {n}"
    Q = torch.eye(n, device=device, dtype=dtype)
    c = torch.cos(torch.tensor(theta, device=device, dtype=dtype))
    s = torch.sin(torch.tensor(theta, device=device, dtype=dtype))
    block = torch.tensor([[c, -s], [s, c]], device=device, dtype=dtype)
    for i in range(0, n, 2):
        Q[i:i+2, i:i+2] = block
    return Q


def theta_for_target_similarity(target_sim: float) -> float:
    """θ = arccos(target_sim)"""
    assert 0 < target_sim <= 1.0, f"Target similarity must be in (0, 1], got {target_sim}"
    return math.acos(target_sim)


def compute_u_similarity(U1: torch.Tensor, U2: torch.Tensor,
                         k: int = None,
                         method: str = "column_aligned") -> float:
    """Column-aligned cosine similarity between two U matrices."""
    if k is None:
        k = min(U1.shape[1], U2.shape[1])
    U1 = U1[:, :k].clone()
    U2 = U2[:, :k].clone()

    if method == "column_aligned":
        dot_products = torch.sum(U1 * U2, dim=0)
        signs = torch.sign(dot_products)
        signs[signs == 0] = 1
        U2_aligned = U2 * signs
        cosines = torch.sum(U1 * U2_aligned, dim=0)
        return torch.mean(torch.abs(cosines)).item()
    elif method == "subspace":
        return (torch.norm(U1.T @ U2, 'fro') ** 2 / k).item()
    else:
        raise ValueError(f"Unknown method: {method}")


# ============================================================================ #
# Perturbation Methods — Block-Only (NO Random P)
# ============================================================================ #

def perturb_controlled_u_block_only(
    X: torch.Tensor,
    target_similarity: float = 0.90,
    seed: int = None,
) -> Tuple[torch.Tensor, dict]:
    """
    Controlled U+V change with exact similarity target — Block-Only.

    X' = Q_block @ X @ Q_block^T

    Where:
    - Q_block is the deterministic block rotation with θ = arccos(target_similarity)
    - NO random P → rotation axes are fixed canonical pairs (0-1, 2-3, ...)
    - SAME Q applied to both U and V

    Properties:
    - U' = Q_block @ U, V' = Q_block @ V  (SAME rotation)
    - similarity(U, U') = similarity(V, V') = target_similarity
    - Σ' = Σ (unchanged)
    - X' is exactly Gaussian
    """
    m, n = X.shape
    assert m == n, f"M ({m}) must equal N ({n}) to use same Q for U and V"

    theta = theta_for_target_similarity(target_similarity)

    # Create block rotation — NO P conjugation
    Q = make_block_rotation_matrix(n, theta, device=X.device, dtype=X.dtype)

    # Apply: X' = Q @ X @ Q^T
    X_perturbed = Q @ X @ Q.T

    # Verify
    U1, S1, Vh1 = torch.linalg.svd(X, full_matrices=False)
    U2, S2, Vh2 = torch.linalg.svd(X_perturbed, full_matrices=False)

    u_sim = compute_u_similarity(U1, U2)
    v_sim = compute_u_similarity(Vh1.T, Vh2.T)

    info = {
        "method": "controlled_u_block_only",
        "u_similarity": u_sim,
        "v_similarity": v_sim,
        "target_similarity": target_similarity,
        "theta_rad": theta,
        "theta_deg": math.degrees(theta),
        "sigma_change": torch.norm(S1 - S2).item() / torch.norm(S1).item(),
        "expected_u_sim": target_similarity,
    }

    return X_perturbed, info


def perturb_controlled_u_with_epsilon_block_only(
    X: torch.Tensor,
    target_similarity: float = 0.90,
    epsilon: float = 0.5,
    sv_percent: float = 30.0,
    seed: int = None,
) -> Tuple[torch.Tensor, dict]:
    """
    Controlled U+V change + random epsilon on SVs — Block-Only.

    Pipeline:
    1. Apply block rotation: X_ortho = Q_block @ X @ Q_block^T
       (NO random P — canonical axes only)
    2. SVD of X_ortho to get U, S, Vh
    3. Perturb random sv_percent% of singular values with random epsilon
    4. Rescale S' to preserve Frobenius norm
    5. Reconstruct: X_final = U_ortho @ diag(S') @ Vh_ortho
    """
    m, n = X.shape
    assert m == n, f"M ({m}) must equal N ({n}) to use same Q for U and V"

    theta = theta_for_target_similarity(target_similarity)

    # Block rotation — NO P
    Q = make_block_rotation_matrix(n, theta, device=X.device, dtype=X.dtype)
    X_ortho = Q @ X @ Q.T

    # Verify U similarity from orthogonal part
    U_orig, S_orig, _ = torch.linalg.svd(X, full_matrices=False)
    U_ortho, S_ortho, Vh_ortho = torch.linalg.svd(X_ortho, full_matrices=False)
    u_sim = compute_u_similarity(U_orig, U_ortho)

    # Perturb SVs
    num_svs = S_ortho.shape[0]
    num_to_perturb = max(1, int(num_svs * sv_percent / 100.0))

    if seed is not None:
        sv_gen = torch.Generator(device='cpu').manual_seed(seed + 1000)
    else:
        sv_gen = None

    S_perturbed = S_ortho.clone()

    if sv_gen is not None:
        indices = torch.randperm(num_svs, generator=sv_gen)[:num_to_perturb]
        perturbations = (torch.rand(num_to_perturb, generator=sv_gen) * 2 - 1) * epsilon
    else:
        indices = torch.randperm(num_svs)[:num_to_perturb]
        perturbations = (torch.rand(num_to_perturb) * 2 - 1) * epsilon

    perturbations = perturbations.to(device=S_ortho.device, dtype=S_ortho.dtype)
    S_perturbed[indices] += perturbations
    S_perturbed = torch.clamp(S_perturbed, min=1e-6)

    # Rescale to preserve Frobenius norm
    original_frob = torch.norm(S_ortho)
    perturbed_frob = torch.norm(S_perturbed)
    S_perturbed = S_perturbed * (original_frob / perturbed_frob)

    # Reconstruct
    X_perturbed = U_ortho @ torch.diag(S_perturbed) @ Vh_ortho

    info = {
        "method": "controlled_u_with_epsilon_block_only",
        "u_similarity": u_sim,
        "target_similarity": target_similarity,
        "theta_rad": theta,
        "theta_deg": math.degrees(theta),
        "epsilon": epsilon,
        "sv_percent": sv_percent,
        "num_svs_perturbed": num_to_perturb,
        "num_svs_total": num_svs,
        "sv_perturbed_indices": sorted(indices.tolist()),
        "sigma_change": torch.norm(S_orig - S_perturbed).item() / torch.norm(S_orig).item(),
        "frobenius_ratio": (torch.norm(S_perturbed) / torch.norm(S_orig)).item(),
        "expected_u_sim": target_similarity,
    }

    return X_perturbed, info


def perturb_fully_random_block_only(
    X: torch.Tensor,
    seed: int = None,
) -> Tuple[torch.Tensor, dict]:
    """
    FULLY randomized perturbation — Block-Only (NO random P).

    ALL parameters are randomly sampled EXCEPT P (which is removed):
    - similarity: random float from [0.84, 0.95]
    - sv_percent: random float from [0, 50]%
    - epsilon: random float from [0.1, 10.0]
    - sv_seed: random int

    Pipeline:
    1. Sample random params from ranges above
    2. Q = Q_block(θ) with θ = arccos(sim)  [NO random P]
    3. X_ortho = Q @ X @ Q^T
    4. SVD of X_ortho → U, S, Vh
    5. Pick random sv_percent% of indices, add random epsilon in [-ε, +ε]
    6. Rescale S' so Frobenius norm is preserved
    7. Reconstruct X_final = U @ diag(S') @ Vh

    Difference from original:
    - Original: Q = P @ Q_block @ P^T  (random rotation axes via P)
    - This:     Q = Q_block             (canonical rotation axes, no P)
    """
    import random as pyrandom
    m, n = X.shape
    assert m == n, f"M ({m}) must equal N ({n}) to use same Q for U and V"

    # ---- Sample ALL params randomly from master seed ----
    rng = pyrandom.Random(seed)

    # NOTE: No p_seed — P is removed
    target_similarity = round(rng.uniform(0.84, 0.95), 4)
    sv_percent = round(rng.uniform(0.0, 50.0), 2)
    epsilon = round(rng.uniform(0.1, 10.0), 2)
    sv_seed = rng.randint(0, 2048)

    # ---- Step 1: Block rotation on BOTH U and V (NO P) ----
    theta = theta_for_target_similarity(target_similarity)
    Q = make_block_rotation_matrix(n, theta, device=X.device, dtype=X.dtype)
    # NOTE: Q IS Q_block directly — no P conjugation

    X_ortho = Q @ X @ Q.T

    # ---- Step 2: Verify U similarity ----
    U_orig, S_orig, _ = torch.linalg.svd(X, full_matrices=False)
    U_ortho, S_ortho, Vh_ortho = torch.linalg.svd(X_ortho, full_matrices=False)
    u_sim = compute_u_similarity(U_orig, U_ortho)

    # ---- Step 3: Perturb random % of singular values ----
    num_svs = S_ortho.shape[0]
    num_to_perturb = max(0, int(num_svs * sv_percent / 100.0))

    S_perturbed = S_ortho.clone()
    perturbed_indices = []

    if num_to_perturb > 0:
        sv_gen = torch.Generator(device='cpu').manual_seed(sv_seed)
        indices = torch.randperm(num_svs, generator=sv_gen)[:num_to_perturb]
        perturbations = (torch.rand(num_to_perturb, generator=sv_gen) * 2 - 1) * epsilon
        perturbations = perturbations.to(device=S_ortho.device, dtype=S_ortho.dtype)
        S_perturbed[indices] += perturbations
        S_perturbed = torch.clamp(S_perturbed, min=1e-6)
        perturbed_indices = sorted(indices.tolist())

    # ---- Step 4: Rescale to preserve Frobenius norm ----
    original_frob = torch.norm(S_ortho)
    perturbed_frob = torch.norm(S_perturbed)
    if perturbed_frob > 0:
        S_perturbed = S_perturbed * (original_frob / perturbed_frob)

    # ---- Step 5: Reconstruct ----
    X_perturbed = U_ortho @ torch.diag(S_perturbed) @ Vh_ortho

    info = {
        "method": "fully_random_block_only",
        "u_similarity": u_sim,
        "target_similarity": target_similarity,
        "theta_rad": theta,
        "theta_deg": math.degrees(theta),
        "sv_seed": sv_seed,
        "epsilon": epsilon,
        "sv_percent": sv_percent,
        "num_svs_perturbed": num_to_perturb,
        "num_svs_total": num_svs,
        "sv_perturbed_indices": perturbed_indices,
        "sigma_change": torch.norm(S_orig - S_perturbed).item() / torch.norm(S_orig).item(),
        "frobenius_ratio": (torch.norm(S_perturbed) / torch.norm(S_orig)).item(),
    }

    return X_perturbed, info


# ============================================================================ #
# Full Pipeline: Latent Perturbation
# ============================================================================ #

def perturb_latent_block_only(
    latent: torch.Tensor,
    method: str = "controlled_u",
    target_similarity: float = 0.90,
    seed: int = None,
    **kwargs,
) -> Tuple[torch.Tensor, dict]:
    """
    Full pipeline: Perturb a latent tensor — block-only (no random P).
    """
    squeeze_output = False
    if latent.dim() == 3:
        latent = latent.unsqueeze(0)
        squeeze_output = True

    b, c, h, w = latent.shape
    X = latent_to_svd_matrix(latent)

    if method == "controlled_u":
        X_perturbed, info = perturb_controlled_u_block_only(X, target_similarity, seed=seed)
    elif method == "controlled_u_with_epsilon":
        epsilon = kwargs.get("epsilon", 0.5)
        sv_percent = kwargs.get("sv_percent", 30.0)
        X_perturbed, info = perturb_controlled_u_with_epsilon_block_only(
            X, target_similarity, epsilon=epsilon, sv_percent=sv_percent, seed=seed
        )
    elif method == "fully_random":
        X_perturbed, info = perturb_fully_random_block_only(X, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method}")

    latent_perturbed = svd_matrix_to_latent(X_perturbed, h, w)

    info["original_mean"] = latent.mean().item()
    info["original_std"] = latent.std().item()
    info["perturbed_mean"] = latent_perturbed.mean().item()
    info["perturbed_std"] = latent_perturbed.std().item()

    if squeeze_output:
        latent_perturbed = latent_perturbed.squeeze(0)

    return latent_perturbed, info


# ============================================================================ #
# NPNet Dataset Generation from Eval CSV
# ============================================================================ #

def _sanitize_prompt(prompt: str, max_len: int = 60) -> str:
    slug = prompt.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug[:max_len].rstrip("_")


def build_latent_filename(prompt: str, prompt_id: int, seed: int) -> str:
    slug = _sanitize_prompt(prompt, max_len=60)
    return f"{slug}_{prompt_id}_{seed}"


def find_all_good_seeds(
    eval_csv: str,
    min_score: float = 1.0,
) -> List[Dict]:
    """Parse eval CSV, find ALL (prompt_id, seed) with score >= min_score."""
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
                "prompt_id": pid, "seed": seed, "score": avg,
                "prompt": prompt_texts[pid], "num_relations": len(scores),
            })

    good.sort(key=lambda x: (x["prompt_id"], x["seed"]))
    return good


def _process_one_target_block_only(args_tuple):
    """Worker: load one .pt target, perturb N times using block-only, save NPZ."""
    pid, target_seed, latent_path, npz_dir_, num_pert, base_seed, start_idx = args_tuple

    try:
        # Resume check
        needed = []
        skipped = 0
        for pert_idx in range(num_pert):
            global_idx = start_idx + pert_idx
            if os.path.isfile(os.path.join(npz_dir_, f"{global_idx}.npz")):
                skipped += 1
            else:
                needed.append((pert_idx, global_idx))

        if not needed:
            return ([start_idx + i for i in range(num_pert)], skipped, None)

        target_latent = torch.load(latent_path, map_location="cpu", weights_only=True)
        if target_latent.dim() == 3:
            target_latent = target_latent.unsqueeze(0)

        target_f32 = target_latent.float()
        X_target = latent_to_svd_matrix(target_f32)
        target_np = target_latent.squeeze(0).half().numpy()
        _, _, h, w = target_f32.shape

        saved_indices = []
        for pert_idx, global_idx in needed:
            master_seed = base_seed + pid * 100_000 + target_seed * 1000 + pert_idx
            X_perturbed, _ = perturb_fully_random_block_only(X_target, seed=master_seed)
            perturbed_latent = svd_matrix_to_latent(X_perturbed, h, w)

            arr_0 = perturbed_latent.squeeze(0).half().numpy()
            arr_1 = target_np
            arr_2 = np.array(global_idx)

            np.savez(os.path.join(npz_dir_, f"{global_idx}.npz"), arr_0, arr_1, arr_2)
            saved_indices.append(global_idx)

        existing_indices = [start_idx + i for i in range(num_pert)
                           if (i, start_idx + i) not in set(needed)]
        return (saved_indices + existing_indices, skipped, None)
    except Exception as exc:
        return ([], 0, f"[ERR] pid={pid} seed={target_seed}: {exc}")


def generate_npnet_dataset_block_only(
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
    Full pipeline: eval CSV → find good seeds → perturb with block-only → save NPZ.

    Uses perturb_fully_random_block_only() — all random EXCEPT no P matrix.
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"Finding good (prompt, seed) pairs from: {eval_csv}")
    print(f"Minimum score threshold: {min_score}")
    print(f"Perturbation: Fully Random Block-Only (NO random P)")

    good_pairs = find_all_good_seeds(eval_csv, min_score=min_score)
    unique_pids = sorted(set(g["prompt_id"] for g in good_pairs))
    print(f"Found {len(good_pairs)} good pairs across {len(unique_pids)} unique prompts")

    if not good_pairs:
        print("No good pairs found! Try lowering --min_score.")
        return

    print(f"Pre-indexing latent files from: {latents_dir}")
    latent_index: Dict[str, str] = {}
    latent_sizes: Dict[str, int] = {}
    for entry in os.scandir(latents_dir):
        if entry.is_file() and entry.name.endswith(".pt"):
            latent_index[entry.name] = entry.path
            latent_sizes[entry.name] = entry.stat().st_size
    print(f"Indexed {len(latent_index)} .pt files")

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

    pool_args = [
        (pid, tseed, lpath, npz_dir, num_perturbations, seed, start_idx)
        for pid, tseed, lpath, prompt_text, start_idx in work_items
    ]

    existing_npzs = sum(1 for e in os.scandir(npz_dir)
                        if e.is_file() and e.name.endswith(".npz")) \
                    if os.path.isdir(npz_dir) else 0
    if existing_npzs:
        print(f"[RESUME] Found {existing_npzs:,} existing NPZ files")

    total_pairs = 0
    total_targets = 0
    load_errors = 0
    total_skipped = 0

    effective_workers = min(num_workers, len(pool_args))
    print(f"Generating NPZ pairs with {effective_workers} workers...")

    if effective_workers <= 1:
        for args_t in tqdm(pool_args, desc="Gen NPZ (block-only-v1)"):
            saved_indices, sk, err = _process_one_target_block_only(args_t)
            if err:
                tqdm.write(err)
                load_errors += 1
            else:
                total_targets += 1
                total_pairs += len(saved_indices)
                total_skipped += sk
    else:
        with mp.Pool(processes=effective_workers) as pool:
            for saved_indices, sk, err in tqdm(
                pool.imap_unordered(_process_one_target_block_only, pool_args, chunksize=64),
                total=len(pool_args),
                desc=f"Gen NPZ (block-only-v1, {effective_workers}w)",
            ):
                if err:
                    tqdm.write(err)
                    load_errors += 1
                else:
                    total_targets += 1
                    total_pairs += len(saved_indices)
                    total_skipped += sk

    if total_skipped:
        print(f"[RESUME] Skipped {total_skipped:,} already-existing NPZs")

    empty_latents += load_errors

    # Write JSONL
    with open(jsonl_path, "w") as f:
        for idx in range(global_idx_counter):
            if idx in index_to_caption:
                entry = {"index": idx, "caption": index_to_caption[idx]}
                f.write(json.dumps(entry) + "\n")
    print(f"JSONL saved: {jsonl_path} ({global_idx_counter} entries)")

    # Save summary
    summary = {
        "perturbation_method": "fully_random_block_only",
        "description": "Fully random perturbation WITHOUT random P conjugation. "
                       "Q = Q_block(theta) directly (canonical rotation axes). "
                       "Similarity, epsilon, sv_percent all random. No P randomization.",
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
        "empty_latents": empty_latents,
        "total_npz_pairs": total_pairs,
        "npz_dir": npz_dir,
        "jsonl_path": jsonl_path,
    }

    summary_path = os.path.join(output_dir, "generation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"NPNet Dataset Generation Complete (Block-Only V1)")
    print(f"{'='*60}")
    print(f"Method:                    Fully Random Block-Only (NO P)")
    print(f"Good (prompt, seed) pairs: {len(good_pairs)}")
    print(f"Targets loaded:            {total_targets}")
    print(f"Perturbations/target:      {num_perturbations}")
    print(f"Total NPZ pairs:           {total_pairs}")
    if total_skipped:
        print(f"Skipped (resume):          {total_skipped}")
        print(f"Newly generated:           {total_pairs - total_skipped}")
    print(f"NPZ directory:             {npz_dir}")
    print(f"Prompt JSONL:              {jsonl_path}")
    print(f"{'='*60}")
    print(f"\nTo train NPNet:")
    print(f"  --data-dir  {npz_dir}")
    print(f"  --prompt-path  {jsonl_path}")
    print(f"  --pick True")


# ============================================================================ #
# Verification / Testing
# ============================================================================ #

def verify_gaussianity(X: torch.Tensor, name: str = "X") -> dict:
    """Verify that a tensor is approximately Gaussian N(0, 1)."""
    x_flat = X.flatten().cpu().numpy()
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
        is_gaussian = (abs(mean) < 0.1 and 0.9 < std < 1.1 and
                       abs(skew) < 0.5 and abs(kurtosis) < 1.0)

    return {
        "name": name, "mean": mean, "std": std, "skew": skew,
        "kurtosis": kurtosis, "ks_stat": ks_stat, "ks_pval": ks_pval,
        "is_gaussian": is_gaussian, "has_scipy": has_scipy,
    }


def demo_block_only():
    """Demonstrate block-only perturbation methods."""
    print("=" * 80)
    print("DEMO: Gaussian-Preserving Perturbation — Block-Only (NO Random P)")
    print("=" * 80)

    torch.manual_seed(42)
    latent = torch.randn(1, 4, 128, 128)

    print(f"\nOriginal latent shape: {latent.shape}")
    print(f"Original mean: {latent.mean():.6f}, std: {latent.std():.6f}")

    X_orig = latent_to_svd_matrix(latent)
    gauss_check = verify_gaussianity(X_orig, "Original")
    print(f"Original Gaussianity: {gauss_check['is_gaussian']}")

    print("\n" + "-" * 80)
    print("Block-Only methods (NO random P — canonical rotation axes only):")
    print("-" * 80)

    methods = [
        ("controlled_u", {"target_similarity": 0.90}),
        ("controlled_u", {"target_similarity": 0.85}),
        ("controlled_u_with_epsilon", {"target_similarity": 0.90, "epsilon": 0.5, "sv_percent": 30.0}),
    ]

    for method, kwargs in methods:
        print(f"\n--- Method: {method} {kwargs} ---")
        latent_pert, info = perturb_latent_block_only(
            latent.clone(), method=method, seed=42, **kwargs
        )
        print(f"  U similarity: {info['u_similarity']:.4f}")
        if 'v_similarity' in info:
            print(f"  V similarity: {info['v_similarity']:.4f}")
        print(f"  Perturbed mean: {info['perturbed_mean']:.6f}, std: {info['perturbed_std']:.6f}")

        X_pert = latent_to_svd_matrix(latent_pert)
        gauss_check = verify_gaussianity(X_pert, f"Perturbed ({method})")
        print(f"  Gaussianity preserved: {gauss_check['is_gaussian']}")

    print("\n" + "-" * 80)
    print("Fully random block-only (5 seeds):")
    print("-" * 80)
    print(f"{'Seed':>6s}  {'Target':>7s}  {'U-sim':>7s}  {'ε':>6s}  {'SV%':>6s}  "
          f"{'Σ-chg':>8s}  {'mean':>8s}  {'std':>8s}")
    print("-" * 70)

    for s in range(5):
        latent_pert, info = perturb_latent_block_only(
            latent.clone(), method="fully_random", seed=s
        )
        print(f"{s:6d}  {info['target_similarity']:7.4f}  {info['u_similarity']:7.4f}  "
              f"{info['epsilon']:6.2f}  {info['sv_percent']:6.1f}  "
              f"{info['sigma_change']:8.4f}  "
              f"{info['perturbed_mean']:8.5f}  {info['perturbed_std']:8.5f}")


# ============================================================================ #
# Main CLI
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(
        description="Gaussian-Preserving Perturbation Block-Only — NO Random P"
    )

    parser.add_argument("--mode", type=str, default="demo",
                        choices=["demo", "generate_dataset"],
                        help="Mode: demo, generate_dataset")

    parser.add_argument("--latent_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)

    parser.add_argument("--method", type=str, default="controlled_u",
                        choices=["controlled_u", "controlled_u_with_epsilon", "fully_random"],
                        help="Perturbation method")
    parser.add_argument("--target_similarity", type=float, default=0.90)
    parser.add_argument("--min_similarity", type=float, default=0.85)
    parser.add_argument("--num_perturbations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--eval_csv", type=str, default=None)
    parser.add_argument("--prompts_csv", type=str, default=None)
    parser.add_argument("--min_score", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)

    args = parser.parse_args()

    if args.mode == "demo":
        demo_block_only()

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

        generate_npnet_dataset_block_only(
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
