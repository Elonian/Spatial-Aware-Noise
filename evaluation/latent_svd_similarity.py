#!/usr/bin/env python3
"""
Latent SVD Similarity Evaluation
================================

Computes SVD-based similarity metrics between pairs of latent tensors,
following the methodology from the Golden Noise paper (arXiv:2411.09502).

Key insight from Golden Noise:
- When comparing initial noise (x_T) vs re-denoised noise (x'_T):
  - U vectors (left singular vectors) are PRESERVED (~0.99 similarity)
  - V vectors (right singular vectors) are PRESERVED (~0.99 similarity)  
  - Singular values (Σ) CHANGE (this encodes semantic information)
  
- This means NPNet only needs to predict new singular values, not U/V

Usage:
    # Compare two directories of latents (initial vs cycled)
    python latent_svd_similarity.py --base_dir /path/to/initial --cycle_dir /path/to/cycled
    
    # Process NPZ files from NPNet training
    python latent_svd_similarity.py --npz_dir /path/to/npz --npz_type training
    
    # Single directory with _initial.pt and _cycleN.pt naming
    python latent_svd_similarity.py --latent_dir /path/to/latents --cycles 1 3
"""

import os
import sys
import argparse
import glob
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
import einops
from tqdm import tqdm


# ===========================================================================
# Configuration
# ===========================================================================
NUM_WORKERS = 8       # Parallel I/O threads
GPU_BATCH_SIZE = 256  # Samples per batched SVD


# ===========================================================================
# Core SVD Functions
# ===========================================================================

def latent_to_svd_form(latent: torch.Tensor) -> torch.Tensor:
    """
    Rearrange latent to SVD-compatible 2D form (as in NPNet's SVDNoiseUnet).
    
    Args:
        latent: [B, C, H, W] where C=4 for SD/SDXL latents
        
    Returns:
        [B, 2*H, 2*W] - e.g., [B, 4, 64, 64] → [B, 128, 128]
                        or   [B, 4, 128, 128] → [B, 256, 256] for SDXL
    """
    return einops.rearrange(latent, "b (a c) h w -> b (a h) (c w)", a=2, c=2)


def compute_cosine_similarity_batched(U1: torch.Tensor, U2: torch.Tensor) -> dict:
    """
    Compute per-vector |cosine similarity| between corresponding columns.
    Vectorized for efficiency.
    
    Args:
        U1, U2: [M, K] or [B, M, K] - singular vector matrices
        
    Returns:
        dict with mean, min, median, max similarity values
    """
    # Dot product of corresponding vectors
    dim = -2 if U1.dim() == 3 else 0
    dot = (U1 * U2).sum(dim=dim)          # [K] or [B, K]
    norm1 = U1.norm(dim=dim)
    norm2 = U2.norm(dim=dim)
    
    cos_sim = dot / (norm1 * norm2 + 1e-8)
    similarities = cos_sim.abs()  # Absolute value (vectors may be flipped)
    
    if similarities.dim() == 1:
        return {
            'mean': similarities.mean().item(),
            'min': similarities.min().item(),
            'median': similarities.median().item(),
            'max': similarities.max().item(),
            'std': similarities.std().item(),
        }
    else:
        return {
            'mean': similarities.mean(dim=-1),
            'min': similarities.min(dim=-1).values,
            'median': similarities.median(dim=-1).values,
            'max': similarities.max(dim=-1).values,
            'std': similarities.std(dim=-1),
        }


def analyze_latent_pair(base: torch.Tensor, cycle: torch.Tensor,
                        device: str = 'cuda', top_k: int = None) -> dict:
    """
    Compute SVD similarity metrics between base and cycle latent.
    
    Args:
        base:  [1, 4, H, W] or [4, H, W] - baseline/initial latent
        cycle: [1, 4, H, W] or [4, H, W] - cycled/re-denoised latent
        device: 'cuda' or 'cpu'
        top_k: Number of singular components to compare (None = ALL)
        
    Returns:
        dict with U_mean, U_min, V_mean, V_min, sigma metrics
    """
    # Ensure batch dimension
    if base.dim() == 3:
        base = base.unsqueeze(0)
    if cycle.dim() == 3:
        cycle = cycle.unsqueeze(0)
    
    base = base.to(device).float()
    cycle = cycle.to(device).float()
    
    # Rearrange to 2D SVD form
    base_2d = latent_to_svd_form(base)    # [1, 2H, 2W]
    cycle_2d = latent_to_svd_form(cycle)
    
    # SVD decomposition: X = U @ diag(s) @ Vh
    U_b, s_b, Vh_b = torch.linalg.svd(base_2d, full_matrices=True)
    U_c, s_c, Vh_c = torch.linalg.svd(cycle_2d, full_matrices=True)
    
    # Remove batch dim
    U_b, Vh_b, s_b = U_b[0], Vh_b[0], s_b[0]
    U_c, Vh_c, s_c = U_c[0], Vh_c[0], s_c[0]
    
    results = {}
    
    # Use all singular vectors if top_k is None
    k = top_k if top_k is not None else s_b.shape[0]
    
    # ----- U vectors (left singular vectors) -----
    U_sim = compute_cosine_similarity_batched(U_b[:, :k], U_c[:, :k])
    results['U_mean_cosine_sim'] = U_sim['mean']
    results['U_min_cosine_sim'] = U_sim['min']
    results['U_median_cosine_sim'] = U_sim['median']
    results['U_std_cosine_sim'] = U_sim['std']
    
    # ----- V vectors (right singular vectors) -----
    # Vh is [N, N], V = Vh.T, so columns of Vh.T are V vectors
    V_sim = compute_cosine_similarity_batched(Vh_b.T[:, :k], Vh_c.T[:, :k])
    results['V_mean_cosine_sim'] = V_sim['mean']
    results['V_min_cosine_sim'] = V_sim['min']
    results['V_median_cosine_sim'] = V_sim['median']
    results['V_std_cosine_sim'] = V_sim['std']
    
    # ----- Singular values (Σ) -----
    s_b_k = s_b[:k]
    s_c_k = s_c[:k]
    
    # Cosine similarity of singular value vectors
    results['sigma_cosine_sim'] = torch.nn.functional.cosine_similarity(
        s_b_k, s_c_k, dim=0).item()
    
    # Relative L2 change
    results['sigma_relative_change'] = (
        torch.norm(s_b_k - s_c_k).item() / (torch.norm(s_b_k).item() + 1e-8)
    )
    
    # Per-value relative change (mean)
    results['sigma_mean_rel_change'] = (
        (s_b_k - s_c_k).abs() / (s_b_k.abs() + 1e-8)
    ).mean().item()
    
    # Energy ratio
    results['sigma_energy_ratio'] = (s_c_k ** 2).sum().item() / ((s_b_k ** 2).sum().item() + 1e-8)
    
    return results


def analyze_latent_batch(base_batch: torch.Tensor, cycle_batch: torch.Tensor,
                         device: str = 'cuda', top_k: int = None) -> list[dict]:
    """
    Batched SVD analysis - processes many samples in one SVD call.
    Much faster than per-sample analysis.
    
    Args:
        base_batch:  [B, 4, H, W]
        cycle_batch: [B, 4, H, W]
        
    Returns:
        List of B metric dicts
    """
    B = base_batch.shape[0]
    
    # Handle [B, 1, 4, H, W] case
    if base_batch.dim() == 5:
        base_batch = base_batch.squeeze(1)
    if cycle_batch.dim() == 5:
        cycle_batch = cycle_batch.squeeze(1)
    
    base_batch = base_batch.to(device).float()
    cycle_batch = cycle_batch.to(device).float()
    
    # Rearrange to 2D
    base_2d = latent_to_svd_form(base_batch)
    cycle_2d = latent_to_svd_form(cycle_batch)
    
    # Batched SVD
    U_b, s_b, Vh_b = torch.linalg.svd(base_2d, full_matrices=True)
    U_c, s_c, Vh_c = torch.linalg.svd(cycle_2d, full_matrices=True)
    
    # Use all singular vectors if top_k is None
    k = top_k if top_k is not None else s_b.shape[-1]
    
    results = []
    for i in range(B):
        U_bi, Vh_bi, s_bi = U_b[i], Vh_b[i], s_b[i]
        U_ci, Vh_ci, s_ci = U_c[i], Vh_c[i], s_c[i]
        
        # U similarity
        U_sim = compute_cosine_similarity_batched(U_bi[:, :k], U_ci[:, :k])
        
        # V similarity
        V_sim = compute_cosine_similarity_batched(Vh_bi.T[:, :k], Vh_ci.T[:, :k])
        
        # Sigma metrics
        s_bi_k = s_bi[:k]
        s_ci_k = s_ci[:k]
        sigma_cos = torch.nn.functional.cosine_similarity(s_bi_k, s_ci_k, dim=0).item()
        sigma_rel = torch.norm(s_bi_k - s_ci_k).item() / (torch.norm(s_bi_k).item() + 1e-8)
        
        results.append({
            'U_mean_cosine_sim': U_sim['mean'],
            'U_min_cosine_sim': U_sim['min'],
            'U_median_cosine_sim': U_sim['median'],
            'V_mean_cosine_sim': V_sim['mean'],
            'V_min_cosine_sim': V_sim['min'],
            'V_median_cosine_sim': V_sim['median'],
            'sigma_cosine_sim': sigma_cos,
            'sigma_relative_change': sigma_rel,
        })
    
    return results


# ===========================================================================
# File I/O Helpers
# ===========================================================================

def load_latent_pt(path: str) -> torch.Tensor:
    """Load latent from .pt file."""
    data = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(data, dict):
        return data.get('latents', data.get('latent', list(data.values())[0]))
    return data


def parse_latent_filename(filename: str) -> dict:
    """
    Parse latent filename to extract metadata.
    
    Supported formats:
    - {prompt}_{id}_{seed}_initial.pt
    - {prompt}_{id}_{seed}_cycleN.pt
    - {prompt}_{id}_{seed}.pt (legacy, treated as cycle 1)
    """
    base = filename.replace('.pt', '')
    
    if base.endswith('_initial'):
        is_initial = True
        cycle = 0
        name_part = base[:-8]
    elif re.search(r'_cycle(\d+)$', base):
        is_initial = False
        match = re.search(r'_cycle(\d+)$', base)
        cycle = int(match.group(1))
        name_part = base[:match.start()]
    else:
        is_initial = False
        cycle = 1
        name_part = base
    
    # Parse: {prompt_text}_{prompt_id}_{seed}
    parts = name_part.rsplit('_', 2)
    if len(parts) >= 3:
        prompt_text, prompt_id, seed = parts[0], parts[1], parts[2]
    elif len(parts) == 2:
        prompt_text, prompt_id, seed = '', parts[0], parts[1]
    else:
        prompt_text, prompt_id, seed = '', name_part, '0'
    
    try:
        seed = int(seed)
    except ValueError:
        pass
    
    return {
        'prompt_id': prompt_id,
        'seed': seed,
        'cycle': cycle,
        'prompt_text': prompt_text,
        'base_name': name_part,
        'is_initial': is_initial,
        'filename': filename,
    }


def discover_latent_pairs(latent_dir: str, cycles: list = None) -> dict:
    """
    Discover initial-cycle pairs in a directory.
    
    Returns:
        {cycle_num: [(initial_path, cycle_path, prompt_id, seed, base_name), ...]}
    """
    initial_files = {}  # base_name -> path
    cycle_files = defaultdict(dict)  # base_name -> {cycle: path}
    
    for entry in os.scandir(latent_dir):
        if not entry.name.endswith('.pt'):
            continue
        parsed = parse_latent_filename(entry.name)
        base_name = parsed['base_name']
        
        if parsed['is_initial']:
            initial_files[base_name] = entry.path
        elif parsed['cycle'] > 0:
            if cycles is None or parsed['cycle'] in cycles:
                cycle_files[base_name][parsed['cycle']] = entry.path
    
    # Build pairs
    pairs_by_cycle = defaultdict(list)
    for base_name, init_path in initial_files.items():
        if base_name not in cycle_files:
            continue
        parsed = parse_latent_filename(os.path.basename(init_path))
        for cycle_num, cycle_path in cycle_files[base_name].items():
            pairs_by_cycle[cycle_num].append((
                init_path, cycle_path,
                parsed['prompt_id'], parsed['seed'], base_name
            ))
    
    return pairs_by_cycle


def load_npz_sample(path: str, input_key: str, golden_key: str) -> dict:
    """Load a single NPZ file."""
    data = np.load(path, allow_pickle=True)
    return {
        'input': torch.from_numpy(data[input_key]).float(),
        'golden': torch.from_numpy(data[golden_key]).float(),
        'path': path,
    }


def detect_npz_keys(npz_dir: str) -> tuple:
    """
    Auto-detect input/golden keys from the first NPZ file in a directory.
    
    Known formats:
      - training / u_perturbation: arr_0 (input), arr_1 (golden), arr_2 (index)
      - inference:                 new_latent (input), golden_noise (golden)
    
    Returns:
        (input_key, golden_key)
    """
    npz_files = [e.path for e in os.scandir(npz_dir) if e.name.endswith('.npz')]
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {npz_dir}")
    
    sample = np.load(npz_files[0], allow_pickle=True)
    keys = list(sample.keys())
    sample.close()
    
    # Prioritized detection
    if 'arr_0' in keys and 'arr_1' in keys:
        return ('arr_0', 'arr_1')
    elif 'new_latent' in keys and 'golden_noise' in keys:
        return ('new_latent', 'golden_noise')
    else:
        raise ValueError(
            f"Cannot auto-detect NPZ keys. Found: {keys}. "
            f"Use --npz_type to specify manually."
        )


# ===========================================================================
# Main Processing Functions
# ===========================================================================

def process_latent_directory(latent_dir: str, cycles: list, device: str,
                             top_k: int, output_dir: str = None,
                             num_workers: int = NUM_WORKERS) -> dict:
    """Process a directory with _initial.pt and _cycleN.pt files."""
    
    print(f"\nScanning {latent_dir}...")
    pairs_by_cycle = discover_latent_pairs(latent_dir, cycles)
    
    if not pairs_by_cycle:
        print("No latent pairs found!")
        return {}
    
    print(f"Found pairs for cycles: {sorted(pairs_by_cycle.keys())}")
    for c in sorted(pairs_by_cycle.keys()):
        print(f"  Cycle {c}: {len(pairs_by_cycle[c])} pairs")
    
    all_results = {}
    
    for cycle_num in sorted(pairs_by_cycle.keys()):
        pairs = pairs_by_cycle[cycle_num]
        print(f"\n{'='*60}")
        print(f"Processing Cycle {cycle_num} ({len(pairs)} pairs)")
        print(f"{'='*60}")
        
        csv_rows = []
        
        def load_pair(p):
            init_path, cyc_path, pid, seed, bn = p
            init_lat = load_latent_pt(init_path)
            cyc_lat = load_latent_pt(cyc_path)
            return init_lat, cyc_lat, pid, seed, bn, init_path, cyc_path
        
        pbar = tqdm(total=len(pairs), desc=f"Cycle {cycle_num}")
        ptr = 0
        
        while ptr < len(pairs):
            chunk = pairs[ptr:ptr + GPU_BATCH_SIZE]
            
            # Parallel load
            loaded = [None] * len(chunk)
            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                futures = {pool.submit(load_pair, p): i for i, p in enumerate(chunk)}
                for fut in as_completed(futures):
                    idx = futures[fut]
                    try:
                        loaded[idx] = fut.result()
                    except Exception as e:
                        print(f"Load error: {e}")
            
            loaded = [x for x in loaded if x is not None and x[0] is not None]
            if not loaded:
                ptr += len(chunk)
                pbar.update(len(chunk))
                continue
            
            # Stack and analyze
            base_batch = torch.stack([x[0] for x in loaded])
            cycle_batch = torch.stack([x[1] for x in loaded])
            
            if base_batch.dim() == 5:
                base_batch = base_batch.squeeze(1)
            if cycle_batch.dim() == 5:
                cycle_batch = cycle_batch.squeeze(1)
            
            metrics_list = analyze_latent_batch(base_batch, cycle_batch, device, top_k)
            
            for item, metrics in zip(loaded, metrics_list):
                _, _, pid, seed, bn, init_p, cyc_p = item
                row = {
                    'prompt_id': pid,
                    'seed': seed,
                    'cycle': cycle_num,
                    'base_name': bn,
                    'initial_file': os.path.basename(init_p),
                    'cycle_file': os.path.basename(cyc_p),
                }
                row.update(metrics)
                csv_rows.append(row)
            
            ptr += len(chunk)
            pbar.update(len(chunk))
        
        pbar.close()
        
        # Create DataFrame
        df = pd.DataFrame(csv_rows)
        
        # Save CSV
        out_dir = output_dir or latent_dir
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, f'svd_similarity_cycle_{cycle_num}.csv')
        df.to_csv(csv_path, index=False)
        print(f"\nSaved: {csv_path} ({len(df)} rows)")
        
        # Print summary
        print_summary(df, cycle_num)
        
        all_results[cycle_num] = df
    
    return all_results


def process_npz_directory(npz_dir: str, npz_type: str = None, device: str = 'cuda',
                          top_k: int = 128, output_dir: str = None,
                          start_idx: int = None, end_idx: int = None,
                          num_workers: int = NUM_WORKERS) -> pd.DataFrame:
    """Process NPZ files from NPNet training/inference."""
    
    # Determine keys based on type
    key_map = {
        'training': ('arr_0', 'arr_1'),
        'same_seed': ('arr_0', 'arr_3'),
        'random_seed': ('new_latent', 'golden_noise'),
        'random_seed_outside': ('new_latent', 'golden_noise'),
        'random_id': ('new_latent', 'golden_noise'),
    }
    if npz_type and npz_type in key_map:
        input_key, golden_key = key_map[npz_type]
    else:
        # Auto-detect from the first NPZ file
        input_key, golden_key = detect_npz_keys(npz_dir)
        npz_type = npz_type or 'auto-detected'
    
    # Discover NPZ files
    npz_files = sorted(
        [e.path for e in os.scandir(npz_dir) if e.name.endswith('.npz')],
        key=lambda p: int(os.path.basename(p).split('.')[0])
        if os.path.basename(p).split('.')[0].isdigit() else p
    )
    
    # Slice if specified
    start_idx = start_idx or 0
    end_idx = end_idx or len(npz_files)
    npz_files = npz_files[start_idx:end_idx]
    
    print(f"\nProcessing {len(npz_files)} NPZ files (type={npz_type})")
    print(f"Keys: input='{input_key}', golden='{golden_key}'")
    
    csv_rows = []
    pbar = tqdm(total=len(npz_files), desc="NPZ→SVD")
    ptr = 0
    
    while ptr < len(npz_files):
        chunk_paths = npz_files[ptr:ptr + GPU_BATCH_SIZE]
        
        # Parallel load
        loaded = [None] * len(chunk_paths)
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {
                pool.submit(load_npz_sample, p, input_key, golden_key): i
                for i, p in enumerate(chunk_paths)
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    loaded[idx] = fut.result()
                except Exception as e:
                    pass
        
        loaded = [x for x in loaded if x is not None]
        if not loaded:
            ptr += len(chunk_paths)
            pbar.update(len(chunk_paths))
            continue
        
        # Stack
        input_batch = torch.stack([x['input'] for x in loaded])
        golden_batch = torch.stack([x['golden'] for x in loaded])
        
        # Batched SVD
        metrics_list = analyze_latent_batch(input_batch, golden_batch, device, top_k)
        
        for item, metrics in zip(loaded, metrics_list):
            row = {'npz_file': os.path.basename(item['path'])}
            row.update(metrics)
            csv_rows.append(row)
        
        ptr += len(chunk_paths)
        pbar.update(len(chunk_paths))
    
    pbar.close()
    
    df = pd.DataFrame(csv_rows)
    
    # Save
    out_dir = output_dir or npz_dir
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'svd_similarity_npz.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path} ({len(df)} rows)")
    
    print_summary(df, 'NPZ')
    
    return df


def process_two_directories(base_dir: str, cycle_dir: str, device: str,
                            top_k: int, output_dir: str = None,
                            num_workers: int = NUM_WORKERS) -> pd.DataFrame:
    """Compare latents from two separate directories."""
    
    print(f"\nBase directory: {base_dir}")
    print(f"Cycle directory: {cycle_dir}")
    
    # Index base files by (prompt_id, seed)
    base_index = {}
    for entry in os.scandir(base_dir):
        if not entry.name.endswith('.pt'):
            continue
        parsed = parse_latent_filename(entry.name)
        key = (parsed['prompt_id'], parsed['seed'])
        base_index[key] = entry.path
    
    # Find matching pairs
    pairs = []
    for entry in os.scandir(cycle_dir):
        if not entry.name.endswith('.pt'):
            continue
        parsed = parse_latent_filename(entry.name)
        key = (parsed['prompt_id'], parsed['seed'])
        if key in base_index:
            pairs.append((base_index[key], entry.path, parsed['prompt_id'], parsed['seed']))
    
    print(f"Found {len(pairs)} matching pairs")
    
    if not pairs:
        return pd.DataFrame()
    
    csv_rows = []
    pbar = tqdm(total=len(pairs), desc="Comparing")
    ptr = 0
    
    while ptr < len(pairs):
        chunk = pairs[ptr:ptr + GPU_BATCH_SIZE]
        
        def load_pair(p):
            return load_latent_pt(p[0]), load_latent_pt(p[1]), p[2], p[3]
        
        loaded = [None] * len(chunk)
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(load_pair, p): i for i, p in enumerate(chunk)}
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    loaded[idx] = fut.result()
                except:
                    pass
        
        loaded = [x for x in loaded if x is not None and x[0] is not None]
        if not loaded:
            ptr += len(chunk)
            pbar.update(len(chunk))
            continue
        
        base_batch = torch.stack([x[0] for x in loaded])
        cycle_batch = torch.stack([x[1] for x in loaded])
        
        if base_batch.dim() == 5:
            base_batch = base_batch.squeeze(1)
        if cycle_batch.dim() == 5:
            cycle_batch = cycle_batch.squeeze(1)
        
        metrics_list = analyze_latent_batch(base_batch, cycle_batch, device, top_k)
        
        for item, metrics in zip(loaded, metrics_list):
            row = {'prompt_id': item[2], 'seed': item[3]}
            row.update(metrics)
            csv_rows.append(row)
        
        ptr += len(chunk)
        pbar.update(len(chunk))
    
    pbar.close()
    
    df = pd.DataFrame(csv_rows)
    
    out_dir = output_dir or cycle_dir
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'svd_similarity.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path} ({len(df)} rows)")
    
    print_summary(df, 'comparison')
    
    return df


def print_summary(df: pd.DataFrame, label: str):
    """Print summary statistics."""
    print(f"\n{'='*60}")
    print(f"  SUMMARY — {label}  ({len(df)} samples)")
    print(f"{'='*60}")
    
    # ---- Headline: U-mean and V-mean ----
    if 'U_mean_cosine_sim' in df.columns and 'V_mean_cosine_sim' in df.columns:
        u_mean = df['U_mean_cosine_sim'].mean()
        v_mean = df['V_mean_cosine_sim'].mean()
        u_std = df['U_mean_cosine_sim'].std()
        v_std = df['V_mean_cosine_sim'].std()
        print(f"\n  ★ U-mean cosine similarity : {u_mean:.4f} ± {u_std:.4f}")
        print(f"  ★ V-mean cosine similarity : {v_mean:.4f} ± {v_std:.4f}")
    
    # ---- Full detail table ----
    metrics = [
        'U_mean_cosine_sim', 'U_min_cosine_sim', 'U_median_cosine_sim',
        'V_mean_cosine_sim', 'V_min_cosine_sim', 'V_median_cosine_sim',
        'sigma_cosine_sim', 'sigma_relative_change',
    ]
    
    print(f"\n  {'Metric':30s}  {'Mean':>8s}  {'Std':>8s}  {'Min':>8s}  {'Max':>8s}")
    print(f"  {'-'*30}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")
    for m in metrics:
        if m in df.columns:
            val = df[m]
            print(f"  {m:30s}  {val.mean():8.4f}  {val.std():8.4f}  {val.min():8.4f}  {val.max():8.4f}")
    
    # ---- Interpretation ----
    print(f"\n  Interpretation (Golden Noise paper):")
    if 'U_mean_cosine_sim' in df.columns:
        u_mean = df['U_mean_cosine_sim'].mean()
        v_mean = df['V_mean_cosine_sim'].mean()
        if u_mean > 0.95 and v_mean > 0.95:
            print(f"    U/V well preserved (>{95}%) → NPNet approach applicable")
        elif u_mean > 0.85:
            print(f"    U partially preserved ({u_mean:.1%}) → controlled perturbation range")
        else:
            print(f"    U/V NOT well preserved → may need full noise prediction")
    
    if 'sigma_relative_change' in df.columns:
        sig_change = df['sigma_relative_change'].mean()
        print(f"    Σ relative change: {sig_change:.2%} → semantic info encoded in singular values")
    
    print()


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compute SVD similarity metrics between latent pairs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single directory with _initial.pt and _cycleN.pt
  python latent_svd_similarity.py --latent_dir /path/to/latents --cycles 1 3

  # Compare two directories
  python latent_svd_similarity.py --base_dir /path/to/initial --cycle_dir /path/to/cycled

  # NPZ files from NPNet
  python latent_svd_similarity.py --npz_dir /path/to/npz --npz_type training
        """
    )
    
    # Mode 1: Single directory
    parser.add_argument('--latent_dir', type=str,
                        help='Directory with _initial.pt and _cycleN.pt files')
    parser.add_argument('--cycles', type=int, nargs='+', default=None,
                        help='Which cycles to evaluate (e.g., --cycles 1 3)')
    
    # Mode 2: Two directories
    parser.add_argument('--base_dir', type=str,
                        help='Base/initial latent directory')
    parser.add_argument('--cycle_dir', type=str,
                        help='Cycled latent directory')
    
    # Mode 3: NPZ directory
    parser.add_argument('--npz_dir', type=str,
                        help='Directory with NPZ files')
    parser.add_argument('--npz_type', type=str, default=None,
                        choices=['training', 'same_seed', 'random_seed', 
                                 'random_seed_outside', 'random_id'],
                        help='NPZ type (determines which keys to use). '
                             'If omitted, keys are auto-detected from the first NPZ file.')
    parser.add_argument('--npz_start', type=int, default=None,
                        help='Start index for NPZ slice')
    parser.add_argument('--npz_end', type=int, default=None,
                        help='End index for NPZ slice')
    
    # Common options
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for CSV results')
    parser.add_argument('--top_k', type=int, default=None,
                        help='Number of singular components (default: None = use ALL)')
    parser.add_argument('--num_workers', type=int, default=NUM_WORKERS,
                        help=f'Parallel I/O threads (default: {NUM_WORKERS})')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    print("="*60)
    print("LATENT SVD SIMILARITY EVALUATION")
    print("="*60)
    print(f"Device: {args.device}")
    print(f"Top-k: {args.top_k}")
    print(f"Workers: {args.num_workers}")
    
    if args.npz_dir:
        process_npz_directory(
            args.npz_dir, args.npz_type, args.device, args.top_k,
            args.output_dir, args.npz_start, args.npz_end,
            num_workers=args.num_workers
        )
    elif args.base_dir and args.cycle_dir:
        process_two_directories(
            args.base_dir, args.cycle_dir, args.device, args.top_k, args.output_dir,
            num_workers=args.num_workers
        )
    elif args.latent_dir:
        process_latent_directory(
            args.latent_dir, args.cycles, args.device, args.top_k, args.output_dir,
            num_workers=args.num_workers
        )
    else:
        print("ERROR: Provide --latent_dir, --npz_dir, or (--base_dir AND --cycle_dir)")
        parser.print_help()
        return
    
    print("\n" + "="*60)
    print("DONE")
    print("="*60)


if __name__ == "__main__":
    main()
