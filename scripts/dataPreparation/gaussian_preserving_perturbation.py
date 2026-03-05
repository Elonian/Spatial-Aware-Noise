#!/usr/bin/env python3
"""
Gaussian-Preserving Latent Perturbation for NPNet Training Data
================================================================

This script creates training pairs (original_latent, perturbed_latent) where:
1. U similarity is controlled to be > threshold (default 0.85)
2. The perturbed latent STAYS in Gaussian distribution (mathematically guaranteed)

Key mathematical insight:
- Random Gaussian matrices are invariant under orthogonal transforms
- X' = Q @ X @ R preserves exact Gaussianity (Q, R orthogonal)
- Right multiply X' = X @ R keeps U UNCHANGED
- Left multiply X' = Q @ X changes U by exactly Q (U' = Q @ U)

For NPNet training:
- We have "best seeds" (high spatial accuracy) and "worst seeds" (low accuracy)
- We can create controlled perturbations that transform one to another
- The perturbation preserves Gaussianity while allowing controlled U/V changes

Usage:
    python gaussian_preserving_perturbation.py \
        --latent_dir /path/to/latents \
        --output_dir /path/to/output \
        --perturbation_type controlled_u \
        --u_similarity_target 0.90 \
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
from functools import partial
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
class PerturbationConfig:
    """Configuration for perturbation generation"""
    # Latent shape: SD=[4,64,64], SDXL=[4,128,128]
    latent_channels: int = 4
    latent_size: int = 128  # H=W for square latents
    
    # SVD reshape: [4, H, W] -> [2H, 2W] (following Golden Noise paper)
    # This gives [256, 256] for SDXL or [128, 128] for SD
    
    # U similarity control
    u_similarity_target: float = 0.90  # Target similarity (must be > 0.85)
    u_similarity_min: float = 0.85     # Minimum acceptable
    
    # Perturbation types
    perturbation_type: str = "controlled_u"  
    # Options: "preserve_u", "controlled_u", "additive_gaussian", "all"
    
    # Number of perturbations per latent
    num_perturbations: int = 5
    
    # Random seed for reproducibility
    seed: int = 42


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
        generator = torch.Generator(device=device).manual_seed(seed)
        A = torch.randn(n, n, device=device, dtype=dtype, generator=generator)
    else:
        A = torch.randn(n, n, device=device, dtype=dtype)
    
    Q, R = torch.linalg.qr(A)
    
    # Fix QR sign convention (ensure determinant +1)
    d = torch.sign(torch.diag(R))
    d[d == 0] = 1
    Q = Q @ torch.diag(d)
    
    return Q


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


# ============================================================================ #
# Perturbation Methods (All Preserve Gaussianity)
# ============================================================================ #

def perturb_preserve_u(X: torch.Tensor, seed: int = None) -> Tuple[torch.Tensor, dict]:
    """
    Perturbation Method 1: Preserve U exactly.
    
    X' = X @ R (right orthogonal multiply)
    
    Properties:
    - U' = U (unchanged)
    - V' = R^T @ V (changed)
    - Σ' = Σ (unchanged)
    - X' is exactly Gaussian
    
    Args:
        X: [M, N] Gaussian matrix
        seed: Random seed
        
    Returns:
        X': Perturbed matrix
        info: Dict with similarity metrics
    """
    n = X.shape[1]
    R = make_random_orthogonal_matrix(n, device=X.device, dtype=X.dtype, seed=seed)
    
    X_perturbed = X @ R
    
    # Verify U similarity
    U1, S1, Vh1 = torch.linalg.svd(X, full_matrices=False)
    U2, S2, Vh2 = torch.linalg.svd(X_perturbed, full_matrices=False)
    
    u_sim = compute_u_similarity(U1, U2)
    
    info = {
        "method": "preserve_u",
        "u_similarity": u_sim,
        "sigma_change": torch.norm(S1 - S2).item() / torch.norm(S1).item(),
        "expected_u_sim": 1.0,
    }
    
    return X_perturbed, info


def perturb_controlled_u(X: torch.Tensor, 
                         target_similarity: float = 0.90,
                         seed: int = None) -> Tuple[torch.Tensor, dict]:
    """
    Perturbation Method 2: Controlled U+V change with exact similarity target.
    
    X' = Q @ X @ Q^T
    
    Where:
    - Q = P @ Q_block(θ) @ P^T  (controlled rotation)
    - SAME Q applied to both U and V
    - θ = arccos(target_similarity)
    
    Properties:
    - U' = Q @ U, V' = Q @ V  (SAME rotation)
    - similarity(U, U') = similarity(V, V') = target_similarity
    - Σ' = Σ (unchanged)
    - X' is exactly Gaussian
    
    Args:
        X: [M, N] Gaussian matrix
        target_similarity: Desired U/V similarity (default 0.90)
        seed: Random seed
        
    Returns:
        X': Perturbed matrix
        info: Dict with similarity metrics
    """
    import random as pyrandom
    m, n = X.shape
    assert m == n, f"M ({m}) must equal N ({n}) to use same Q for U and V"
    
    # Compute rotation angle for target similarity
    theta = theta_for_target_similarity(target_similarity)
    
    # Derive seed for single Q
    rng = pyrandom.Random(seed)
    p_seed = rng.randint(0, 2**31)
    
    # Create ONE controlled rotation Q (N×N, for BOTH U and V)
    Q_block = make_block_rotation_matrix(n, theta, device=X.device, dtype=X.dtype)
    P = make_random_orthogonal_matrix(n, device=X.device, dtype=X.dtype, seed=p_seed)
    Q = P @ Q_block @ P.T
    
    # Apply perturbation: X' = Q @ X @ Q^T  (SAME Q for both sides)
    X_perturbed = Q @ X @ Q.T
    
    # Verify similarities
    U1, S1, Vh1 = torch.linalg.svd(X, full_matrices=False)
    U2, S2, Vh2 = torch.linalg.svd(X_perturbed, full_matrices=False)
    
    u_sim = compute_u_similarity(U1, U2)
    v_sim = compute_u_similarity(Vh1.T, Vh2.T)
    
    info = {
        "method": "controlled_u",
        "u_similarity": u_sim,
        "v_similarity": v_sim,
        "target_similarity": target_similarity,
        "theta_rad": theta,
        "theta_deg": math.degrees(theta),
        "sigma_change": torch.norm(S1 - S2).item() / torch.norm(S1).item(),
        "expected_u_sim": target_similarity,
    }
    
    return X_perturbed, info


def perturb_controlled_u_randomized(X: torch.Tensor,
                                    target_similarity: float = 0.90,
                                    seed: int = None) -> Tuple[torch.Tensor, dict]:
    """
    Perturbation Method 2b: Randomized controlled U change.
    
    X' = Q' @ X @ R
    
    Where:
    - Q' = P @ Q_block @ P^T  (conjugated block rotation)
    - Q_block is the deterministic block rotation with θ = arccos(target_similarity)
    - P is a random orthogonal matrix (randomizes the rotation axes)
    - R is a random orthogonal matrix
    
    Key insight: P @ Q @ P^T has the SAME eigenvalues as Q, so it preserves
    the same U similarity (cos θ), but rotates along RANDOM axes instead of
    the fixed (0,1), (2,3), ... pairs. This gives infinitely many different
    transforms that all achieve the exact same target similarity.
    
    Properties:
    - U' = Q' @ U where Q' = P @ Q_block @ P^T
    - similarity(U, U') = cos(θ) = target_similarity (SAME as deterministic)
    - Σ' = Σ (unchanged)
    - X' is exactly Gaussian
    - Different P seeds give DIFFERENT perturbations with SAME similarity
    
    Args:
        X: [M, N] Gaussian matrix
        target_similarity: Desired U similarity (default 0.90)
        seed: Random seed
        
    Returns:
        X': Perturbed matrix
        info: Dict with similarity metrics
    """
    import random as pyrandom
    m, n = X.shape
    assert m == n, f"M ({m}) must equal N ({n}) to use same Q for U and V"
    
    # Compute rotation angle for target similarity
    theta = theta_for_target_similarity(target_similarity)
    
    # Derive seed for single Q from master seed
    rng = pyrandom.Random(seed)
    p_seed = rng.randint(0, 2**31)
    
    # Create ONE controlled rotation Q (N×N, for BOTH U and V)
    Q_block = make_block_rotation_matrix(n, theta, device=X.device, dtype=X.dtype)
    P = make_random_orthogonal_matrix(n, device=X.device, dtype=X.dtype, seed=p_seed)
    Q = P @ Q_block @ P.T
    
    # Apply perturbation: X' = Q @ X @ Q^T  (SAME Q for both sides)
    X_perturbed = Q @ X @ Q.T
    
    # Verify similarities
    U1, S1, Vh1 = torch.linalg.svd(X, full_matrices=False)
    U2, S2, Vh2 = torch.linalg.svd(X_perturbed, full_matrices=False)
    
    u_sim = compute_u_similarity(U1, U2)
    v_sim = compute_u_similarity(Vh1.T, Vh2.T)
    
    info = {
        "method": "controlled_u_randomized",
        "u_similarity": u_sim,
        "v_similarity": v_sim,
        "target_similarity": target_similarity,
        "theta_rad": theta,
        "theta_deg": math.degrees(theta),
        "sigma_change": torch.norm(S1 - S2).item() / torch.norm(S1).item(),
        "expected_u_sim": target_similarity,
    }
    
    return X_perturbed, info


def perturb_controlled_u_randomized_with_epsilon(
    X: torch.Tensor,
    target_similarity: float = 0.90,
    epsilon: float = 0.5,
    sv_percent: float = 30.0,
    seed: int = None,
) -> Tuple[torch.Tensor, dict]:
    """
    Perturbation Method 2c: Randomized controlled U + random epsilon on SVs.
    
    Complete randomized perturbation pipeline:
    1. Apply randomized orthogonal transform: X_ortho = Q' @ X @ R
       where Q' = P @ Q_block @ P^T (controls U similarity via cos(theta))
    2. SVD of X_ortho to get its U, S, V
    3. Verify U similarity (should = target) - this is BEFORE SV perturbation
    4. Perturb random sv_percent% of singular values with random epsilon
       - Positions are RANDOM (not ordered)
       - Epsilon values are random in [-epsilon, +epsilon]
    5. Rescale S' so sum(S'^2) = sum(S^2) -> preserves Frobenius norm -> std ~ 1
    6. Reconstruct: X_final = U_ortho @ diag(S') @ Vh_ortho
    
    Example (30%, epsilon=0.5):
        Original S:  [45.2, 43.1, 41.8, 40.5, 39.2, 38.0, 37.1, 36.5, ...]
                                   ^                  ^           ^
                              randomly picked     randomly picked  randomly picked
        Perturbed S: [45.2, 43.1, 42.3, 40.5, 39.2, 37.6, 37.1, 36.9, ...]
                                  +0.5              -0.4          +0.4
        Then rescaled so sum(S'^2) = sum(S^2)
    
    Properties:
    - U similarity = cos(theta) = target_similarity (exactly controlled)
    - Singular values perturbed at random positions with random magnitudes
    - Frobenius norm preserved (rescaled) -> std ~ 1 maintained
    - Mean stays ~ 0 (orthogonal transforms preserve zero-mean)
    - Different seeds -> completely different perturbations
    
    Args:
        X: [M, N] Gaussian matrix
        target_similarity: Desired U similarity (default 0.90)
        epsilon: Max epsilon magnitude for SV perturbation (default 0.5)
        sv_percent: Percentage of SVs to perturb (0-100, default 30.0)
        seed: Random seed
        
    Returns:
        X': Perturbed matrix
        info: Dict with similarity metrics and perturbation details
    """
    import random as pyrandom
    m, n = X.shape
    assert m == n, f"M ({m}) must equal N ({n}) to use same Q for U and V"
    
    # ---- Step 1: Apply controlled orthogonal transform to BOTH U and V ----
    theta = theta_for_target_similarity(target_similarity)
    
    # Derive seed for single Q from master seed
    rng = pyrandom.Random(seed)
    p_seed = rng.randint(0, 2**31)
    
    # ONE controlled rotation Q (N×N, SAME for both U and V)
    Q_block = make_block_rotation_matrix(n, theta, device=X.device, dtype=X.dtype)
    P = make_random_orthogonal_matrix(n, device=X.device, dtype=X.dtype, seed=p_seed)
    Q = P @ Q_block @ P.T
    
    # Apply orthogonal transform: X' = Q @ X @ Q^T  (SAME Q both sides)
    X_ortho = Q @ X @ Q.T
    
    # ---- Step 2: Verify U similarity from orthogonal part ----
    U_orig, S_orig, _ = torch.linalg.svd(X, full_matrices=False)
    U_ortho, S_ortho, Vh_ortho = torch.linalg.svd(X_ortho, full_matrices=False)
    u_sim = compute_u_similarity(U_orig, U_ortho)
    # At this point: u_sim should be exactly target_similarity
    # S_ortho should be exactly S_orig (orthogonal transforms preserve SVs)
    
    # ---- Step 3: Perturb random % of singular values ----
    num_svs = S_ortho.shape[0]
    num_to_perturb = max(1, int(num_svs * sv_percent / 100.0))
    
    # Use separate seed for SV perturbation (seed + 1000) so it's independent of P/R
    if seed is not None:
        sv_gen = torch.Generator(device='cpu').manual_seed(seed + 1000)
    else:
        sv_gen = None
    
    S_perturbed = S_ortho.clone()
    
    # Pick random indices (NOT ordered - truly random positions)
    if sv_gen is not None:
        indices = torch.randperm(num_svs, generator=sv_gen)[:num_to_perturb]
        perturbations = (torch.rand(num_to_perturb, generator=sv_gen) * 2 - 1) * epsilon
    else:
        indices = torch.randperm(num_svs)[:num_to_perturb]
        perturbations = (torch.rand(num_to_perturb) * 2 - 1) * epsilon
    
    perturbations = perturbations.to(device=S_ortho.device, dtype=S_ortho.dtype)
    S_perturbed[indices] += perturbations
    
    # Ensure all SVs stay positive
    S_perturbed = torch.clamp(S_perturbed, min=1e-6)
    
    # ---- Step 4: Rescale to preserve Frobenius norm -> preserves std ~ 1 ----
    original_frob = torch.norm(S_ortho)
    perturbed_frob = torch.norm(S_perturbed)
    S_perturbed = S_perturbed * (original_frob / perturbed_frob)
    
    # ---- Step 5: Reconstruct with U/V from orthogonal step + perturbed SVs ----
    # This preserves the U similarity from the orthogonal transform
    # while adding SV diversity
    X_perturbed = U_ortho @ torch.diag(S_perturbed) @ Vh_ortho
    
    info = {
        "method": "controlled_u_randomized_with_epsilon",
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


def perturb_fully_random(
    X: torch.Tensor,
    seed: int = None,
) -> Tuple[torch.Tensor, dict]:
    """
    Perturbation Method 2d: FULLY randomized perturbation with maximum entropy.
    
    ALL parameters are randomly sampled:
    - P seed: random int from [0, 2048]
    - similarity: random float from [0.84, 0.95]
    - sv_percent: random float from [0, 50]%
    - epsilon: random float from [0.1, 10.0]
    
    Pipeline:
    1. Sample random params from the ranges above
    2. Q' = P @ Q_block(θ) @ P^T  (randomized orthogonal, θ = arccos(sim))
    3. X_ortho = Q' @ X @ R
    4. SVD of X_ortho -> U, S, Vh
    5. Pick random sv_percent% of indices, add random epsilon in [-ε, +ε]
    6. Rescale S' so Frobenius norm is preserved (keeps std ~ 1)
    7. Reconstruct X_final = U @ diag(S') @ Vh
    
    Properties:
    - U similarity in [0.84, 0.95] (randomly chosen, exactly achieved)
    - Mean ~ 0, Std ~ 1 preserved
    - Every call with different seed -> completely different perturbation
    - Maximum entropy: seed, similarity, epsilon %, epsilon value ALL random
    
    Args:
        X: [M, N] Gaussian matrix  
        seed: Master seed (controls all randomness reproducibly)
        
    Returns:
        X': Perturbed matrix
        info: Dict with all sampled parameters and metrics
    """
    import random
    m, n = X.shape
    assert m == n, f"M ({m}) must equal N ({n}) to use same Q for U and V"
    
    # ---- Sample ALL params randomly from master seed ----
    rng = random.Random(seed)
    
    p_seed = rng.randint(0, 2**31)                          # P seed
    target_similarity = round(rng.uniform(0.84, 0.95), 4)   # sim: 0.84 to 0.95
    sv_percent = round(rng.uniform(0.0, 50.0), 2)           # SV%: 0 to 50%
    epsilon = round(rng.uniform(0.1, 10.0), 2)              # eps: 0.1 to 10.0
    sv_seed = rng.randint(0, 2048)                          # SV perturbation seed
    
    # ---- Step 1: Controlled orthogonal transform on BOTH U and V ----
    theta = theta_for_target_similarity(target_similarity)
    
    Q_block = make_block_rotation_matrix(n, theta, device=X.device, dtype=X.dtype)
    P = make_random_orthogonal_matrix(n, device=X.device, dtype=X.dtype, seed=p_seed)
    Q = P @ Q_block @ P.T
    
    X_ortho = Q @ X @ Q.T
    
    # ---- Step 2: Verify U similarity from orthogonal part ----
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
    
    # ---- Step 4: Rescale to preserve Frobenius norm -> preserves std ~ 1 ----
    original_frob = torch.norm(S_ortho)
    perturbed_frob = torch.norm(S_perturbed)
    if perturbed_frob > 0:
        S_perturbed = S_perturbed * (original_frob / perturbed_frob)
    
    # ---- Step 5: Reconstruct ----
    X_perturbed = U_ortho @ torch.diag(S_perturbed) @ Vh_ortho
    
    info = {
        "method": "fully_random",
        "u_similarity": u_sim,
        "target_similarity": target_similarity,
        "theta_rad": theta,
        "theta_deg": math.degrees(theta),
        "p_seed": p_seed,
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


def perturb_additive_gaussian(X: torch.Tensor, 
                              rho: float = 0.95,
                              seed: int = None) -> Tuple[torch.Tensor, dict]:
    """
    Perturbation Method 3: Additive Gaussian (Ornstein-Uhlenbeck style).
    
    X' = ρ * X + √(1 - ρ²) * Z
    
    Where Z is iid Gaussian.
    
    Properties:
    - X' is exactly Gaussian with same variance as X
    - corr(X_ij, X'_ij) = ρ
    - U similarity is NOT deterministically controlled (depends on singular value gaps)
    
    Args:
        X: [M, N] Gaussian matrix
        rho: Correlation coefficient (0, 1]
        seed: Random seed
        
    Returns:
        X': Perturbed matrix
        info: Dict with similarity metrics
    """
    assert 0 < rho <= 1.0, f"rho must be in (0, 1], got {rho}"
    
    if seed is not None:
        # Save and restore random state for reproducibility
        old_state = torch.get_rng_state()
        torch.manual_seed(seed)
        Z = torch.randn(X.shape, device=X.device, dtype=X.dtype)
        torch.set_rng_state(old_state)
    else:
        Z = torch.randn(X.shape, device=X.device, dtype=X.dtype)
    
    # Ornstein-Uhlenbeck perturbation
    X_perturbed = rho * X + math.sqrt(1 - rho**2) * Z
    
    # Verify U similarity
    U1, S1, Vh1 = torch.linalg.svd(X, full_matrices=False)
    U2, S2, Vh2 = torch.linalg.svd(X_perturbed, full_matrices=False)
    
    u_sim = compute_u_similarity(U1, U2)
    
    info = {
        "method": "additive_gaussian",
        "u_similarity": u_sim,
        "rho": rho,
        "sigma_change": torch.norm(S1 - S2).item() / torch.norm(S1).item(),
        "expected_correlation": rho,
    }
    
    return X_perturbed, info


def perturb_spatial_quadrant(X: torch.Tensor,
                             quadrant: str = "left",
                             target_similarity: float = 0.90,
                             seed: int = None) -> Tuple[torch.Tensor, dict]:
    """
    Perturbation Method 4: Spatial-aware perturbation (for spatial tasks).
    
    Apply different perturbation strengths to spatial quadrants.
    Useful for creating training pairs where left/right or top/bottom
    spatial energy differs.
    
    Args:
        X: [M, N] Gaussian matrix (reshaped from [4, H, W])
        quadrant: "left", "right", "top", "bottom"
        target_similarity: Desired overall U similarity
        seed: Random seed
        
    Returns:
        X': Perturbed matrix
        info: Dict with similarity metrics
    """
    m, n = X.shape
    h, w = m // 2, n // 2  # Assuming [2H, 2W] reshape
    
    # Start with identity-like Q and random R
    theta = theta_for_target_similarity(target_similarity)
    Q = make_block_rotation_matrix(m, theta, device=X.device, dtype=X.dtype)
    R = make_random_orthogonal_matrix(n, device=X.device, dtype=X.dtype, seed=seed)
    
    # Modify Q based on quadrant (apply stronger rotation to target quadrant)
    theta_strong = theta * 1.5  # Stronger rotation for target
    Q_strong = make_block_rotation_matrix(m, theta_strong, device=X.device, dtype=X.dtype)
    
    # Apply quadrant-specific rotation
    if quadrant == "left":
        # Stronger rotation in left half columns affects left spatial region
        Q[:, :n//2] = Q_strong[:, :n//2]
    elif quadrant == "right":
        Q[:, n//2:] = Q_strong[:, n//2:]
    elif quadrant == "top":
        Q[:m//2, :] = Q_strong[:m//2, :]
    elif quadrant == "bottom":
        Q[m//2:, :] = Q_strong[m//2:, :]
    
    X_perturbed = Q @ X @ R
    
    # Verify U similarity
    U1, S1, Vh1 = torch.linalg.svd(X, full_matrices=False)
    U2, S2, Vh2 = torch.linalg.svd(X_perturbed, full_matrices=False)
    
    u_sim = compute_u_similarity(U1, U2)
    
    info = {
        "method": "spatial_quadrant",
        "quadrant": quadrant,
        "u_similarity": u_sim,
        "target_similarity": target_similarity,
    }
    
    return X_perturbed, info


# ============================================================================ #
# Full Pipeline: Latent Perturbation
# ============================================================================ #

def perturb_latent(latent: torch.Tensor,
                   method: str = "controlled_u",
                   target_similarity: float = 0.90,
                   seed: int = None,
                   **kwargs) -> Tuple[torch.Tensor, dict]:
    """
    Full pipeline: Perturb a latent tensor while preserving Gaussianity.
    
    Args:
        latent: [B, 4, H, W] or [4, H, W] latent tensor
        method: Perturbation method
        target_similarity: Target U similarity
        seed: Random seed
        **kwargs: Additional method-specific arguments
        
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
    if method == "preserve_u":
        X_perturbed, info = perturb_preserve_u(X, seed=seed)
    elif method == "controlled_u":
        X_perturbed, info = perturb_controlled_u(X, target_similarity, seed=seed)
    elif method == "controlled_u_randomized":
        X_perturbed, info = perturb_controlled_u_randomized(X, target_similarity, seed=seed)
    elif method == "controlled_u_randomized_with_epsilon":
        epsilon = kwargs.get("epsilon", 0.5)
        sv_percent = kwargs.get("sv_percent", 30.0)
        X_perturbed, info = perturb_controlled_u_randomized_with_epsilon(
            X, target_similarity, epsilon=epsilon, sv_percent=sv_percent, seed=seed
        )
    elif method == "fully_random":
        X_perturbed, info = perturb_fully_random(X, seed=seed)
    elif method == "additive_gaussian":
        rho = kwargs.get("rho", 0.95)
        X_perturbed, info = perturb_additive_gaussian(X, rho=rho, seed=seed)
    elif method == "spatial_quadrant":
        quadrant = kwargs.get("quadrant", "left")
        X_perturbed, info = perturb_spatial_quadrant(X, quadrant, target_similarity, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Reshape back to latent form
    latent_perturbed = svd_matrix_to_latent(X_perturbed, h, w)
    
    # Verify Gaussianity (should be approximately N(0,1))
    info["original_mean"] = latent.mean().item()
    info["original_std"] = latent.std().item()
    info["perturbed_mean"] = latent_perturbed.mean().item()
    info["perturbed_std"] = latent_perturbed.std().item()
    
    if squeeze_output:
        latent_perturbed = latent_perturbed.squeeze(0)
    
    return latent_perturbed, info


# ============================================================================ #
# Batch Processing for NPNet Training Data
# ============================================================================ #

def generate_training_pairs(latent_dir: str,
                            output_dir: str,
                            config: PerturbationConfig) -> None:
    """
    Generate training pairs for NPNet from a directory of latents.
    
    Creates (original_latent, perturbed_latent) pairs where:
    - U similarity is controlled
    - Perturbed latent is exactly Gaussian
    
    Args:
        latent_dir: Directory containing .pt latent files
        output_dir: Output directory for training pairs
        config: Perturbation configuration
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all latent files
    latent_files = list(Path(latent_dir).glob("*.pt"))
    print(f"Found {len(latent_files)} latent files")
    
    # Set random seed
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # Process each latent
    all_infos = []
    
    for latent_file in tqdm(latent_files, desc="Generating pairs"):
        # Load latent
        latent = torch.load(latent_file, map_location="cpu", weights_only=True)
        
        # Generate multiple perturbations per latent
        for pert_idx in range(config.num_perturbations):
            seed = config.seed + hash(str(latent_file)) + pert_idx
            
            methods_to_apply = []
            if config.perturbation_type == "all":
                methods_to_apply = ["preserve_u", "controlled_u", "additive_gaussian"]
            else:
                methods_to_apply = [config.perturbation_type]
            
            for method in methods_to_apply:
                # Apply perturbation
                latent_perturbed, info = perturb_latent(
                    latent.float(),
                    method=method,
                    target_similarity=config.u_similarity_target,
                    seed=seed,
                )
                
                # Only save if U similarity meets threshold
                if info["u_similarity"] >= config.u_similarity_min:
                    # Save training pair
                    stem = latent_file.stem
                    pair_name = f"{stem}_{method}_{pert_idx}"
                    
                    pair_data = {
                        "original": latent.half(),  # Save as fp16
                        "perturbed": latent_perturbed.half(),
                        "info": info,
                    }
                    
                    save_path = os.path.join(output_dir, f"{pair_name}.pt")
                    torch.save(pair_data, save_path)
                    
                    info["file"] = pair_name
                    all_infos.append(info)
                else:
                    print(f"  Skipped {latent_file.name} {method}: "
                          f"U_sim={info['u_similarity']:.4f} < {config.u_similarity_min}")
    
    # Save summary
    import json
    summary_path = os.path.join(output_dir, "generation_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "config": vars(config),
            "num_pairs": len(all_infos),
            "mean_u_similarity": np.mean([i["u_similarity"] for i in all_infos]),
            "std_u_similarity": np.std([i["u_similarity"] for i in all_infos]),
        }, f, indent=2)
    
    print(f"\nGenerated {len(all_infos)} training pairs")
    print(f"Mean U similarity: {np.mean([i['u_similarity'] for i in all_infos]):.4f}")
    print(f"Saved to: {output_dir}")


# ============================================================================ #
# Verification / Testing Functions
# ============================================================================ #

def verify_gaussianity(X: torch.Tensor, name: str = "X") -> dict:
    """
    Verify that a tensor is approximately Gaussian N(0, 1).
    
    Uses:
    - Mean test (should be ~0)
    - Variance test (should be ~1)
    - Skewness test (should be ~0)
    - Kurtosis test (should be ~0 for excess kurtosis)
    - Kolmogorov-Smirnov test (if scipy available)
    """
    x_flat = X.flatten().cpu().numpy()
    
    # Basic statistics
    mean = np.mean(x_flat)
    std = np.std(x_flat)
    
    # Compute skewness manually: E[(X-mu)^3] / sigma^3
    x_centered = x_flat - mean
    skew = np.mean(x_centered**3) / (std**3)
    
    # Compute excess kurtosis manually: E[(X-mu)^4] / sigma^4 - 3
    kurtosis = np.mean(x_centered**4) / (std**4) - 3
    
    # Try scipy for more rigorous test
    try:
        from scipy import stats as sp_stats
        ks_stat, ks_pval = sp_stats.kstest(x_flat, 'norm')
        has_scipy = True
    except ImportError:
        # Fallback: simple heuristic check
        # For N(0,1): mean≈0, std≈1, skew≈0, kurtosis≈0
        ks_stat, ks_pval = np.nan, np.nan
        has_scipy = False
    
    # Determine if Gaussian based on available tests
    if has_scipy:
        is_gaussian = ks_pval > 0.01  # Conservative threshold
    else:
        # Heuristic: check if statistics are close to expected values
        is_gaussian = (abs(mean) < 0.1 and 
                       0.9 < std < 1.1 and 
                       abs(skew) < 0.5 and 
                       abs(kurtosis) < 1.0)
    
    result = {
        "name": name,
        "mean": mean,
        "std": std,
        "skew": skew,
        "kurtosis": kurtosis,
        "ks_stat": ks_stat,
        "ks_pval": ks_pval,
        "is_gaussian": is_gaussian,
        "has_scipy": has_scipy,
    }
    
    return result


def demo_perturbation_methods():
    """
    Demonstrate all perturbation methods with verification.
    """
    print("=" * 80)
    print("DEMO: Gaussian-Preserving Latent Perturbation Methods")
    print("=" * 80)
    
    # Create random Gaussian latent (SDXL size: [1, 4, 128, 128])
    torch.manual_seed(42)
    latent = torch.randn(1, 4, 128, 128)
    
    print(f"\nOriginal latent shape: {latent.shape}")
    print(f"Original mean: {latent.mean():.6f}, std: {latent.std():.6f}")
    
    # Verify original is Gaussian
    X_orig = latent_to_svd_matrix(latent)
    gauss_check = verify_gaussianity(X_orig, "Original")
    print(f"Original Gaussianity: {gauss_check['is_gaussian']} (KS p-val={gauss_check['ks_pval']:.4f})")
    
    print("\n" + "-" * 80)
    
    # Test each method
    methods = [
        ("preserve_u", {}),
        ("controlled_u", {"target_similarity": 0.90}),
        ("controlled_u", {"target_similarity": 0.85}),
        ("additive_gaussian", {"rho": 0.95}),
        ("additive_gaussian", {"rho": 0.80}),
    ]
    
    for method, kwargs in methods:
        print(f"\n--- Method: {method} {kwargs} ---")
        
        latent_pert, info = perturb_latent(
            latent.clone(), 
            method=method, 
            seed=42,
            **kwargs
        )
        
        print(f"  U similarity: {info['u_similarity']:.4f}")
        print(f"  Perturbed mean: {info['perturbed_mean']:.6f}, std: {info['perturbed_std']:.6f}")
        
        # Verify Gaussianity
        X_pert = latent_to_svd_matrix(latent_pert)
        gauss_check = verify_gaussianity(X_pert, f"Perturbed ({method})")
        print(f"  Gaussianity preserved: {gauss_check['is_gaussian']} (KS p-val={gauss_check['ks_pval']:.4f})")
        
        if method == "controlled_u" and "target_similarity" in kwargs:
            target = kwargs["target_similarity"]
            actual = info["u_similarity"]
            diff = abs(actual - target)
            print(f"  Target vs Actual U-sim: {target:.4f} vs {actual:.4f} (diff={diff:.4f})")


# ============================================================================ #
# NPNet Dataset Generation from Eval CSV
# ============================================================================ #

def _sanitize_prompt(prompt: str, max_len: int = 60) -> str:
    """
    Turn a prompt into a filesystem-safe slug.
    
    MUST match the logic in scripts/generate_spatial_seeds.py exactly
    so we can reconstruct the filename from (prompt_text, prompt_id, seed).
    """
    slug = prompt.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug[:max_len].rstrip("_")


def build_latent_filename(prompt: str, prompt_id: int, seed: int) -> str:
    """
    Reconstruct the latent filename stem: {slug}_{prompt_id}_{seed}
    
    Matches the naming convention in generate_spatial_seeds.py:
        e.g. "a_carrot_on_the_left_of_a_strawberry_in_a_sunlit_garden_1_0"
    """
    slug = _sanitize_prompt(prompt, max_len=60)
    return f"{slug}_{prompt_id}_{seed}"


def find_all_good_seeds(
    eval_csv: str,
    min_score: float = 1.0,
) -> List[Dict]:
    """
    Parse the eval CSV and find ALL (prompt_id, seed) pairs that pass the
    score threshold.  Every qualifying seed becomes a separate target latent.
    
    For each (prompt_id, seed), computes:
        score = (sum of binary_score across all relations) / (num relations)
    
    Returns every pair where score >= min_score — NOT just one per prompt.
    
    Args:
        eval_csv: Path to merged eval results CSV
        min_score: Minimum average score (0-1) to consider a seed "good".
                   1.0 = ALL relations must be correct (strictest).
                   0.5 = at least half correct.
        
    Returns:
        List of dicts, each:
            {
                "prompt_id": int,
                "seed": int,
                "score": float,
                "prompt": str,
                "num_relations": int,
            }
        Sorted by (prompt_id, seed) for deterministic ordering.
    """
    # Group: (prompt_id, seed) -> list of binary scores
    seed_scores: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    # Also store prompt text per prompt_id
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
    
    # Sort for deterministic ordering
    good.sort(key=lambda x: (x["prompt_id"], x["seed"]))
    return good


def _process_one_target(args_tuple):
    """Worker: load one .pt target, perturb N times, save NPZ files.
    Must be at module level for multiprocessing pickling.
    
    Each perturbation gets a pre-assigned global_index used as:
      - NPZ filename: {global_index}.npz
      - arr_2 value:  global_index
    
    Supports resumption: if {global_index}.npz already exists on disk,
    that perturbation is skipped.  Only missing NPZs are generated.
    If ALL perturbations already exist, the target latent is never loaded.
    
    Returns (list_of_global_indices_saved, num_skipped, error_msg_or_None)."""
    pid, target_seed, latent_path, npz_dir_, num_pert, base_seed, start_idx = args_tuple
    try:
        # ── Check which perturbations still need to be generated ──────── #
        needed = []  # list of (pert_idx, global_idx)
        skipped = 0
        for pert_idx in range(num_pert):
            global_idx = start_idx + pert_idx
            npz_path = os.path.join(npz_dir_, f"{global_idx}.npz")
            if os.path.isfile(npz_path):
                skipped += 1
            else:
                needed.append((pert_idx, global_idx))
        
        # If everything is already done, skip loading the target entirely
        if not needed:
            all_indices = [start_idx + i for i in range(num_pert)]
            return (all_indices, skipped, None)
        
        # ── Load target latent (only if at least one NPZ is missing) ──── #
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
            master_seed = base_seed + pid * 100_000 + target_seed * 1000 + pert_idx
            X_perturbed, _ = perturb_fully_random(X_target, seed=master_seed)
            perturbed_latent = svd_matrix_to_latent(X_perturbed, h, w)
            
            arr_0 = perturbed_latent.squeeze(0).half().numpy()
            arr_1 = target_np
            arr_2 = np.array(global_idx)
            
            npz_name = f"{global_idx}.npz"
            np.savez(os.path.join(npz_dir_, npz_name), arr_0, arr_1, arr_2)
            saved_indices.append(global_idx)
        
        # Include already-existing indices in the returned list so the
        # caller's total count stays accurate
        existing_indices = [start_idx + i for i in range(num_pert)
                           if (i, start_idx + i) not in set(needed)]
        return (saved_indices + existing_indices, skipped, None)
    except Exception as exc:
        return ([], 0, f"[ERR] pid={pid} seed={target_seed}: {exc}")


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
    Full pipeline: eval CSV → find ALL good (prompt, seed) pairs → perturb → save.
    
    Creates the NPNet training dataset:
    - NPZ files in output_dir/npz/ with arr_0=input_noise, arr_1=target_noise, arr_2=prompt_index
    - JSONL file (prompt_index_mapping.jsonl) mapping indices to captions
    
    The training code (NoiseDataset with pick=True) consumes:
    - data_dir  → directory of NPZ files
    - prompt_path → JSONL file where each line is {"index": N, "caption": "..."}
    
    Pipeline:
    1. Parse eval CSV row by row — every (prompt_id, seed) with score >= min_score
       is a target latent (NOT just one per prompt!)
    2. Load the corresponding latent: {slug}_{pid}_{seed}.pt
    3. That latent = target (arr_1 = optimized/golden noise)
    4. Generate num_perturbations perturbed latents using perturb_fully_random()
    5. Each perturbed latent = input (arr_0 = original/random noise)
    6. Save each pair as NPZ
    
    Args:
        eval_csv: Path to eval_results_combined.csv
        latents_dir: Directory containing .pt latent files
        prompts_csv: Path to spatial_prompts_train.csv (for reference)
        output_dir: Where to save NPZ files + JSONL
        num_perturbations: Number of perturbed inputs per good latent
        min_score: Minimum score (0-1) to consider a seed "good" (1.0 = all correct)
        seed: Base random seed for perturbation generation
        num_workers: Number of parallel workers (1 = sequential, >1 = multiprocessing)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # ── Step 1: Find ALL good (prompt_id, seed) pairs ──────────────────── #
    print(f"Finding all good (prompt, seed) pairs from: {eval_csv}")
    print(f"Minimum score threshold: {min_score}")
    good_pairs = find_all_good_seeds(eval_csv, min_score=min_score)
    
    unique_pids = sorted(set(g["prompt_id"] for g in good_pairs))
    print(f"Found {len(good_pairs)} good (prompt, seed) pairs "
          f"across {len(unique_pids)} unique prompts (score >= {min_score})")
    
    if not good_pairs:
        print("No good pairs found! Try lowering --min_score.")
        return
    
    # ── Step 2: Build prompt index mapping ─────────────────────────────── #
    # Collect prompt text per pid (take from first occurrence)
    pid_to_prompt: Dict[int, str] = {}
    for g in good_pairs:
        if g["prompt_id"] not in pid_to_prompt:
            pid_to_prompt[g["prompt_id"]] = g["prompt"]
    
    # Save JSONL mapping — will be written AFTER generation so we know
    # exactly which indices succeeded.  For now just note the path.
    jsonl_path = os.path.join(output_dir, "prompt_index_mapping.jsonl")
    print(f"JSONL will be saved to: {jsonl_path}")
    
    # ── Step 3: Pre-index all latent files (fast os.scandir) ──────────── #
    print(f"Pre-indexing latent files from: {latents_dir}")
    latent_index: Dict[str, str] = {}   # filename -> full path
    latent_sizes: Dict[str, int] = {}   # filename -> file size in bytes
    for entry in os.scandir(latents_dir):
        if entry.is_file() and entry.name.endswith(".pt"):
            latent_index[entry.name] = entry.path
            latent_sizes[entry.name] = entry.stat().st_size
    print(f"Indexed {len(latent_index)} .pt files")
    
    # Show example target filename for reference
    if good_pairs:
        ex = good_pairs[0]
        ex_stem = build_latent_filename(ex["prompt"], ex["prompt_id"], ex["seed"])
        print(f"Example target .pt file: {ex_stem}.pt")
        print(f"  prompt_id={ex['prompt_id']}, seed={ex['seed']}")
        print(f"  prompt: {ex['prompt']!r}")
    
    # ── Step 4: Generate NPZ training pairs (parallel) ──────────────── #
    npz_dir = os.path.join(output_dir, "data")
    os.makedirs(npz_dir, exist_ok=True)
    
    # Pre-filter: resolve latent paths and skip missing/empty before spawning workers
    # Also pre-assign sequential global indices and record caption per index
    work_items = []  # list of (pid, target_seed, latent_path, prompt_text, start_idx)
    missing_latents = 0
    empty_latents = 0
    global_idx_counter = 0
    # index_to_caption: maps global_index -> caption (for JSONL)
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
        
        # Pre-assign global indices for this target's perturbations
        start_idx = global_idx_counter
        for pert_idx in range(num_perturbations):
            index_to_caption[global_idx_counter] = prompt_text
            global_idx_counter += 1
        
        work_items.append((pid, target_seed, latent_index[latent_fname], prompt_text, start_idx))
    
    print(f"Work items after pre-filter: {len(work_items)} "
          f"(missing={missing_latents}, empty={empty_latents})")
    print(f"Pre-assigned {global_idx_counter} sequential indices "
          f"(0 to {global_idx_counter - 1})")
    
    # Build args for each work item
    pool_args = [
        (pid, tseed, lpath, npz_dir, num_perturbations, seed, start_idx)
        for pid, tseed, lpath, prompt_text, start_idx in work_items
    ]
    
    total_pairs = 0
    total_targets = 0
    load_errors = 0
    total_skipped = 0
    
    # ── Resume support: scan existing NPZs ─────────────────────────────── #
    existing_npzs = set()
    if os.path.isdir(npz_dir):
        for entry in os.scandir(npz_dir):
            if entry.is_file() and entry.name.endswith('.npz'):
                existing_npzs.add(entry.name)
    
    if existing_npzs:
        print(f"[RESUME] Found {len(existing_npzs):,} existing NPZ files in {npz_dir}")
        print(f"[RESUME] Will skip already-generated perturbations.")
    
    effective_workers = min(num_workers, len(pool_args))
    print(f"Generating NPZ pairs with {effective_workers} workers...")
    
    if effective_workers <= 1:
        # Single-process path (simpler, useful for debugging)
        for args_t in tqdm(pool_args, desc="Generating NPNet pairs"):
            saved_indices, skipped, err = _process_one_target(args_t)
            if err:
                tqdm.write(err)
                load_errors += 1
            else:
                total_targets += 1
                total_pairs += len(saved_indices)
                total_skipped += skipped
    else:
        # Multi-process path
        with mp.Pool(processes=effective_workers) as pool:
            for saved_indices, skipped, err in tqdm(
                pool.imap_unordered(_process_one_target, pool_args, chunksize=64),
                total=len(pool_args),
                desc=f"Generating NPNet pairs ({effective_workers}w)",
            ):
                if err:
                    tqdm.write(err)
                    load_errors += 1
                else:
                    total_targets += 1
                    total_pairs += len(saved_indices)
                    total_skipped += skipped
    
    if total_skipped > 0:
        print(f"[RESUME] Skipped {total_skipped:,} already-existing NPZ files")
    
    empty_latents += load_errors
    
    # ── Step 5: Write JSONL (one entry per NPZ, sequential index) ───── #
    with open(jsonl_path, "w") as f:
        for idx in range(global_idx_counter):
            if idx in index_to_caption:
                entry = {"index": idx, "caption": index_to_caption[idx]}
                f.write(json.dumps(entry) + "\n")
    print(f"JSONL saved: {jsonl_path} ({global_idx_counter} entries)")
    
    # ── Step 5: Save generation summary ────────────────────────────────── #
    summary = {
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
    print(f"NPNet Dataset Generation Complete")
    print(f"{'='*60}")
    print(f"Good (prompt, seed) pairs:  {len(good_pairs)}")
    print(f"Unique prompts:            {len(unique_pids)}")
    print(f"Targets loaded:            {total_targets}")
    print(f"Missing latents:           {missing_latents}")
    print(f"Empty/corrupt latents:     {empty_latents}")
    print(f"Perturbations/target:      {num_perturbations}")
    print(f"Total NPZ pairs:           {total_pairs}")
    if total_skipped > 0:
        print(f"Skipped (already existed):  {total_skipped}")
        print(f"Newly generated:           {total_pairs - total_skipped}")
    print(f"NPZ directory:             {npz_dir}")
    print(f"Prompt JSONL:              {jsonl_path}")
    print(f"Summary:                   {summary_path}")
    print(f"{'='*60}")
    print(f"\nTo train NPNet, use:")
    print(f"  --data-dir  {npz_dir}")
    print(f"  --prompt-path  {jsonl_path}")
    print(f"  --pick True")


# ============================================================================ #
# Main CLI
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(
        description="Generate Gaussian-preserving latent perturbations for NPNet training"
    )
    
    # Mode
    parser.add_argument("--mode", type=str, default="demo",
                        choices=["demo", "generate", "verify", "generate_dataset"],
                        help="Mode: demo, generate, verify, generate_dataset")
    
    # Paths
    parser.add_argument("--latent_dir", type=str, default=None,
                        help="Input directory containing .pt latent files")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for training pairs")
    
    # Perturbation config
    parser.add_argument("--method", type=str, default="controlled_u",
                        choices=["preserve_u", "controlled_u", "additive_gaussian", "all"],
                        help="Perturbation method")
    parser.add_argument("--target_similarity", type=float, default=0.90,
                        help="Target U similarity (for controlled_u)")
    parser.add_argument("--min_similarity", type=float, default=0.85,
                        help="Minimum acceptable U similarity")
    parser.add_argument("--num_perturbations", type=int, default=5,
                        help="Number of perturbations per latent")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    # ── generate_dataset mode args ──────────────────────────────────────── #
    parser.add_argument("--eval_csv", type=str, default=None,
                        help="[generate_dataset] Path to merged eval results CSV "
                             "(e.g. eval_results_combined.csv)")
    parser.add_argument("--prompts_csv", type=str, default=None,
                        help="[generate_dataset] Path to spatial prompts CSV "
                             "(e.g. spatial_prompts_train.csv)")
    parser.add_argument("--min_score", type=float, default=1.0,
                        help="[generate_dataset] Minimum avg binary_score (0-1) "
                             "to consider a seed 'good'. 1.0 = all relations correct.")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="[generate_dataset] Number of parallel workers for NPZ generation")
    
    args = parser.parse_args()
    
    if args.mode == "demo":
        demo_perturbation_methods()
    
    elif args.mode == "generate":
        if args.latent_dir is None or args.output_dir is None:
            print("Error: --latent_dir and --output_dir required for generate mode")
            return
        
        config = PerturbationConfig(
            perturbation_type=args.method,
            u_similarity_target=args.target_similarity,
            u_similarity_min=args.min_similarity,
            num_perturbations=args.num_perturbations,
            seed=args.seed,
        )
        
        generate_training_pairs(args.latent_dir, args.output_dir, config)
    
    elif args.mode == "verify":
        if args.latent_dir is None:
            print("Error: --latent_dir required for verify mode")
            return
        
        # Load and verify Gaussianity of existing pairs
        latent_files = list(Path(args.latent_dir).glob("*.pt"))
        print(f"Verifying {len(latent_files)} files...")
        
        for f in latent_files[:10]:  # Sample first 10
            data = torch.load(f, map_location="cpu", weights_only=True)
            if isinstance(data, dict) and "original" in data:
                orig_check = verify_gaussianity(data["original"], f"orig:{f.name}")
                pert_check = verify_gaussianity(data["perturbed"], f"pert:{f.name}")
                print(f"{f.name}: orig_gauss={orig_check['is_gaussian']}, "
                      f"pert_gauss={pert_check['is_gaussian']}, "
                      f"u_sim={data['info']['u_similarity']:.4f}")
    
    elif args.mode == "generate_dataset":
        # ── Validate required args ─────────────────────────────────────── #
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
