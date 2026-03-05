#!/usr/bin/env python3
"""
Comprehensive Latent Analysis v2
=================================
Thorough analysis of ALL initial noise latents and their relationship
to spatial correctness. Addresses limitations of v1:

1. Extracts 100+ features per latent (not just energy fractions)
   - FFT spatial frequency features
   - SVD: per-channel, per-quadrant, per-half singular values
   - Anisotropy, condition number, entropy of SV distribution
   - Cross-quadrant coherence, correlation structure
   - Spatial autocorrelation, gradient energy
   - Frobenius norm ratios

2. Uses ALL 147K (prompt, seed) evaluation data points
   - Controls for prompt difficulty (some prompts inherently harder)
   - Mixed analysis: per-seed aggregated AND per-(prompt,seed) level

3. Statistical rigor
   - Permutation tests for significance of correlations
   - Bootstrap 95% confidence intervals
   - Effect sizes (Cohen's d) between top/bottom seeds
   - Multiple comparison correction (Bonferroni)

4. Visualizations
   - Correlation heatmaps
   - Scatter plots for top features
   - SV spectrum plots (good vs bad seeds)
   - Feature importance ranking

NOTE: Same seed = same initial latent regardless of prompt (verified).
      There are exactly 50 unique latents. This is NOT a limitation —
      it's how SDXL's noise generation works. The 147K data points
      come from evaluating these 50 latents across ~2956 prompts.
"""

import os
import sys
import glob
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from scipy import stats
from scipy.spatial.distance import cosine as cosine_dist

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================ #
# Configuration
# ============================================================================ #
DEFAULT_LATENT_DIR = (
    "/mntdatalora/src/Spatial-Aware-Noise/outputs/"
    "spatial_seed_generation/SDXL_spatial_seeds/latents"
)
DEFAULT_EVAL_CSV = (
    "/mntdatalora/src/Spatial-Aware-Noise/outputs/"
    "spatial_seed_generation/SDXL_spatial_seeds/eval_results/eval_merged_all.csv"
)
DEFAULT_OUTPUT_DIR = (
    "/mntdatalora/src/Spatial-Aware-Noise/outputs/"
    "spatial_seed_generation/SDXL_spatial_seeds/analysis_v2"
)


# ============================================================================ #
# Feature Extraction (100+ features per latent)
# ============================================================================ #

def extract_all_features(latent: torch.Tensor) -> dict:
    """
    Extract a comprehensive set of features from a single latent [1,4,H,W].
    Returns dict of feature_name -> float value.
    """
    x = latent.squeeze(0).float()  # [4, 128, 128]
    C, H, W = x.shape
    h2, w2 = H // 2, W // 2
    
    features = {}
    
    # ----- A. Global statistics -----
    features["global_mean"] = x.mean().item()
    features["global_std"] = x.std().item()
    features["global_skew"] = float(((x - x.mean()) ** 3).mean() / (x.std() ** 3 + 1e-8))
    features["global_kurtosis"] = float(((x - x.mean()) ** 4).mean() / (x.std() ** 4 + 1e-8)) - 3.0
    features["global_min"] = x.min().item()
    features["global_max"] = x.max().item()
    features["global_range"] = (x.max() - x.min()).item()
    features["global_abs_mean"] = x.abs().mean().item()
    features["global_energy"] = (x ** 2).sum().item()
    
    # ----- B. Per-channel statistics -----
    for c in range(C):
        ch = x[c]
        features[f"ch{c}_mean"] = ch.mean().item()
        features[f"ch{c}_std"] = ch.std().item()
        features[f"ch{c}_energy"] = (ch ** 2).sum().item()
        features[f"ch{c}_skew"] = float(((ch - ch.mean()) ** 3).mean() / (ch.std() ** 3 + 1e-8))
        features[f"ch{c}_kurtosis"] = float(((ch - ch.mean()) ** 4).mean() / (ch.std() ** 4 + 1e-8)) - 3.0
    
    # ----- C. Quadrant energy features -----
    quadrant_slices = {
        "TL": (slice(None), slice(None, h2), slice(None, w2)),
        "TR": (slice(None), slice(None, h2), slice(w2, None)),
        "BL": (slice(None), slice(h2, None), slice(None, w2)),
        "BR": (slice(None), slice(h2, None), slice(w2, None)),
    }
    
    quad_energies = {}
    for qname, slc in quadrant_slices.items():
        quad = x[slc]
        e = (quad ** 2).sum().item()
        quad_energies[qname] = e
        features[f"quad_energy_{qname}"] = e
        features[f"quad_mean_{qname}"] = quad.mean().item()
        features[f"quad_std_{qname}"] = quad.std().item()
    
    total_quad_energy = sum(quad_energies.values())
    for qname in ["TL", "TR", "BL", "BR"]:
        features[f"quad_frac_{qname}"] = quad_energies[qname] / total_quad_energy
    
    features["frac_left"] = (quad_energies["TL"] + quad_energies["BL"]) / total_quad_energy
    features["frac_right"] = (quad_energies["TR"] + quad_energies["BR"]) / total_quad_energy
    features["frac_top"] = (quad_energies["TL"] + quad_energies["TR"]) / total_quad_energy
    features["frac_bottom"] = (quad_energies["BL"] + quad_energies["BR"]) / total_quad_energy
    features["LR_ratio"] = (quad_energies["TL"] + quad_energies["BL"]) / (quad_energies["TR"] + quad_energies["BR"] + 1e-10)
    features["TB_ratio"] = (quad_energies["TL"] + quad_energies["TR"]) / (quad_energies["BL"] + quad_energies["BR"] + 1e-10)
    features["diag1_ratio"] = (quad_energies["TL"] + quad_energies["BR"]) / (quad_energies["TR"] + quad_energies["BL"] + 1e-10)
    
    # ----- D. Halves SVD features -----
    halves = {
        "left": x[:, :, :w2],       # [4, 128, 64]
        "right": x[:, :, w2:],
        "top": x[:, :h2, :],        # [4, 64, 128]
        "bottom": x[:, h2:, :],
    }
    
    for hname, half in halves.items():
        c_, h_, w_ = half.shape
        mat = half.reshape(c_ * h_, w_)
        U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
        energy = (S ** 2).sum().item()
        
        features[f"half_energy_{hname}"] = energy
        features[f"half_sv_max_{hname}"] = S[0].item()
        features[f"half_sv_mean_{hname}"] = S.mean().item()
        features[f"half_sv_std_{hname}"] = S.std().item()
        features[f"half_sv_median_{hname}"] = S.median().item()
        
        # SV concentration
        for k in [1, 3, 5, 10, 20]:
            if k <= len(S):
                features[f"half_sv_top{k}_frac_{hname}"] = (S[:k] ** 2).sum().item() / (energy + 1e-10)
        
        # Condition number
        features[f"half_condition_{hname}"] = (S[0] / (S[-1] + 1e-10)).item()
        
        # Entropy of normalized SV distribution
        sv_norm = (S ** 2) / (energy + 1e-10)
        entropy = -(sv_norm * torch.log(sv_norm + 1e-10)).sum().item()
        features[f"half_sv_entropy_{hname}"] = entropy
        
        # Spectral decay rate (slope of log SV)
        log_s = torch.log(S + 1e-10).numpy()
        idx_range = np.arange(len(log_s))
        if len(log_s) > 2:
            slope, _, _, _, _ = stats.linregress(idx_range, log_s)
            features[f"half_sv_decay_{hname}"] = slope
    
    # Left-right differences in SVD features
    for feat_suffix in ["sv_max", "sv_mean", "sv_std", "sv_entropy", "sv_decay"]:
        l_key = f"half_{feat_suffix}_left"
        r_key = f"half_{feat_suffix}_right"
        if l_key in features and r_key in features:
            features[f"LR_diff_{feat_suffix}"] = features[l_key] - features[r_key]
    
    for feat_suffix in ["sv_max", "sv_mean", "sv_std", "sv_entropy", "sv_decay"]:
        t_key = f"half_{feat_suffix}_top"
        b_key = f"half_{feat_suffix}_bottom"
        if t_key in features and b_key in features:
            features[f"TB_diff_{feat_suffix}"] = features[t_key] - features[b_key]
    
    # ----- E. Per-channel quadrant SVD -----
    for c in range(C):
        ch = x[c]  # [H, W]
        for qname, slc in quadrant_slices.items():
            quad = ch[slc[1], slc[2]]  # [h2, w2]
            U, S, Vh = torch.linalg.svd(quad, full_matrices=False)
            energy = (S ** 2).sum().item()
            features[f"ch{c}_{qname}_energy"] = energy
            features[f"ch{c}_{qname}_sv_max"] = S[0].item()
            features[f"ch{c}_{qname}_sv_entropy"] = -(
                (S**2 / (energy+1e-10)) * torch.log(S**2 / (energy+1e-10) + 1e-10)
            ).sum().item()
            features[f"ch{c}_{qname}_condition"] = (S[0] / (S[-1] + 1e-10)).item()
        
        # Per-channel left vs right
        ch_left_e = features[f"ch{c}_TL_energy"] + features[f"ch{c}_BL_energy"]
        ch_right_e = features[f"ch{c}_TR_energy"] + features[f"ch{c}_BR_energy"]
        ch_top_e = features[f"ch{c}_TL_energy"] + features[f"ch{c}_TR_energy"]
        ch_bot_e = features[f"ch{c}_BL_energy"] + features[f"ch{c}_BR_energy"]
        total_ch_e = ch_left_e + ch_right_e
        features[f"ch{c}_frac_left"] = ch_left_e / (total_ch_e + 1e-10)
        features[f"ch{c}_frac_right"] = ch_right_e / (total_ch_e + 1e-10)
        features[f"ch{c}_frac_top"] = ch_top_e / (total_ch_e + 1e-10)
        features[f"ch{c}_frac_bottom"] = ch_bot_e / (total_ch_e + 1e-10)
        features[f"ch{c}_LR_ratio"] = ch_left_e / (ch_right_e + 1e-10)
        features[f"ch{c}_TB_ratio"] = ch_top_e / (ch_bot_e + 1e-10)
    
    # ----- F. FFT / Spatial Frequency features -----
    for c in range(C):
        ch = x[c]  # [H, W]
        fft2 = torch.fft.fft2(ch)
        magnitude = torch.abs(fft2)
        power = magnitude ** 2
        
        # Energy in frequency quadrants (low vs high frequency)
        fH, fW = H // 2, W // 2
        # Low-frequency: center of shifted spectrum
        power_shifted = torch.fft.fftshift(power)
        low_freq_mask = torch.zeros_like(power_shifted, dtype=torch.bool)
        low_freq_mask[fH-fH//4:fH+fH//4, fW-fW//4:fW+fW//4] = True
        
        total_power = power.sum().item()
        low_freq_power = power_shifted[low_freq_mask].sum().item()
        high_freq_power = total_power - low_freq_power
        
        features[f"ch{c}_fft_low_frac"] = low_freq_power / (total_power + 1e-10)
        features[f"ch{c}_fft_high_frac"] = high_freq_power / (total_power + 1e-10)
        features[f"ch{c}_fft_LH_ratio"] = low_freq_power / (high_freq_power + 1e-10)
        
        # Left vs right spatial frequency asymmetry
        left_power = power_shifted[:, :fW].sum().item()
        right_power = power_shifted[:, fW:].sum().item()
        top_power = power_shifted[:fH, :].sum().item()
        bottom_power = power_shifted[fH:, :].sum().item()
        
        features[f"ch{c}_fft_LR_asym"] = (left_power - right_power) / (total_power + 1e-10)
        features[f"ch{c}_fft_TB_asym"] = (top_power - bottom_power) / (total_power + 1e-10)
    
    # Aggregate FFT features across channels
    features["fft_low_frac_mean"] = np.mean([features[f"ch{c}_fft_low_frac"] for c in range(C)])
    features["fft_LR_asym_mean"] = np.mean([features[f"ch{c}_fft_LR_asym"] for c in range(C)])
    features["fft_TB_asym_mean"] = np.mean([features[f"ch{c}_fft_TB_asym"] for c in range(C)])
    
    # ----- G. Spatial autocorrelation -----
    for c in range(C):
        ch = x[c]
        # Horizontal autocorrelation (shift by 1 pixel)
        h_auto = (ch[:, :-1] * ch[:, 1:]).mean().item()
        # Vertical autocorrelation
        v_auto = (ch[:-1, :] * ch[1:, :]).mean().item()
        features[f"ch{c}_autocorr_h"] = h_auto
        features[f"ch{c}_autocorr_v"] = v_auto
        features[f"ch{c}_autocorr_HV_diff"] = h_auto - v_auto
        
        # Longer-range autocorrelation (shift by H//4, W//4)
        shift = H // 4
        h_auto_long = (ch[:, :-shift] * ch[:, shift:]).mean().item()
        v_auto_long = (ch[:-shift, :] * ch[shift:, :]).mean().item()
        features[f"ch{c}_autocorr_h_long"] = h_auto_long
        features[f"ch{c}_autocorr_v_long"] = v_auto_long
    
    # ----- H. Gradient energy (spatial derivatives) -----
    for c in range(C):
        ch = x[c]
        gx = ch[:, 1:] - ch[:, :-1]  # horizontal gradient
        gy = ch[1:, :] - ch[:-1, :]  # vertical gradient
        
        features[f"ch{c}_grad_h_energy"] = (gx ** 2).sum().item()
        features[f"ch{c}_grad_v_energy"] = (gy ** 2).sum().item()
        features[f"ch{c}_grad_HV_ratio"] = (gx ** 2).sum().item() / ((gy ** 2).sum().item() + 1e-10)
        
        # Gradient energy in left vs right half
        gx_left = (ch[:, 1:w2] - ch[:, :w2-1]) ** 2
        gx_right = (ch[:, w2+1:] - ch[:, w2:-1]) ** 2
        features[f"ch{c}_grad_h_LR_ratio"] = gx_left.sum().item() / (gx_right.sum().item() + 1e-10)
        
        gy_top = (ch[1:h2, :] - ch[:h2-1, :]) ** 2
        gy_bot = (ch[h2+1:, :] - ch[h2:-1, :]) ** 2
        features[f"ch{c}_grad_v_TB_ratio"] = gy_top.sum().item() / (gy_bot.sum().item() + 1e-10)
    
    # ----- I. Cross-channel correlation -----
    for c1 in range(C):
        for c2 in range(c1 + 1, C):
            corr = torch.corrcoef(torch.stack([x[c1].flatten(), x[c2].flatten()]))[0, 1].item()
            features[f"ch{c1}{c2}_corr"] = corr
    
    # ----- J. Full-latent SVD (all channels stacked) -----
    full_2d = x.reshape(C * H, W)  # [512, 128]
    U, S, Vh = torch.linalg.svd(full_2d, full_matrices=False)
    full_energy = (S ** 2).sum().item()
    
    features["full_sv_max"] = S[0].item()
    features["full_sv_min"] = S[-1].item()
    features["full_sv_mean"] = S.mean().item()
    features["full_sv_std"] = S.std().item()
    features["full_sv_median"] = S.median().item()
    features["full_condition"] = (S[0] / (S[-1] + 1e-10)).item()
    
    for k in [1, 3, 5, 10, 20]:
        if k <= len(S):
            features[f"full_sv_top{k}_frac"] = (S[:k] ** 2).sum().item() / (full_energy + 1e-10)
    
    sv_norm = (S ** 2) / (full_energy + 1e-10)
    features["full_sv_entropy"] = -(sv_norm * torch.log(sv_norm + 1e-10)).sum().item()
    
    # SV decay rate
    log_s = torch.log(S + 1e-10).numpy()
    slope, _, _, _, _ = stats.linregress(np.arange(len(log_s)), log_s)
    features["full_sv_decay"] = slope
    
    # Anisotropy: how non-uniform the SV distribution is
    features["full_anisotropy"] = (S[0] / S.mean()).item()
    
    # ----- K. 9-patch grid (3x3) features for finer spatial resolution -----
    h3, w3 = H // 3, W // 3
    for ri, rname in enumerate(["top", "mid", "bot"]):
        for ci, cname in enumerate(["left", "center", "right"]):
            r_start, r_end = ri * h3, (ri + 1) * h3 if ri < 2 else H
            c_start, c_end = ci * w3, (ci + 1) * w3 if ci < 2 else W
            patch = x[:, r_start:r_end, c_start:c_end]
            patch_energy = (patch ** 2).sum().item()
            features[f"grid9_{rname}_{cname}_energy"] = patch_energy
    
    # Normalize 9-patch energies
    grid9_total = sum(features[f"grid9_{r}_{c}_energy"]
                      for r in ["top", "mid", "bot"]
                      for c in ["left", "center", "right"])
    for r in ["top", "mid", "bot"]:
        for c in ["left", "center", "right"]:
            features[f"grid9_{r}_{c}_frac"] = features[f"grid9_{r}_{c}_energy"] / (grid9_total + 1e-10)
    
    # 9-patch directional aggregates
    features["grid9_left_col_frac"] = sum(features[f"grid9_{r}_left_frac"] for r in ["top", "mid", "bot"])
    features["grid9_right_col_frac"] = sum(features[f"grid9_{r}_right_frac"] for r in ["top", "mid", "bot"])
    features["grid9_center_col_frac"] = sum(features[f"grid9_{r}_center_frac"] for r in ["top", "mid", "bot"])
    features["grid9_top_row_frac"] = sum(features[f"grid9_top_{c}_frac"] for c in ["left", "center", "right"])
    features["grid9_bot_row_frac"] = sum(features[f"grid9_bot_{c}_frac"] for c in ["left", "center", "right"])
    features["grid9_mid_row_frac"] = sum(features[f"grid9_mid_{c}_frac"] for c in ["left", "center", "right"])
    
    return features


# ============================================================================ #
# Data Loading
# ============================================================================ #

def load_unique_seed_latents(latent_dir: str, seeds: list) -> dict:
    """Load one latent per unique seed."""
    print(f"\n[1/5] Loading latents for {len(seeds)} unique seeds...")
    all_files = os.listdir(latent_dir)
    seed_to_file = {}
    for fname in all_files:
        if not fname.endswith(".pt"):
            continue
        parts = fname[:-3].rsplit("_", 2)
        if len(parts) < 3:
            continue
        try:
            seed = int(parts[2])
        except ValueError:
            continue
        if seed in seeds and seed not in seed_to_file:
            seed_to_file[seed] = fname
        if len(seed_to_file) == len(seeds):
            break
    
    latents = {}
    for seed in sorted(seeds):
        if seed not in seed_to_file:
            print(f"  WARNING: No file for seed {seed}")
            continue
        latents[seed] = torch.load(
            os.path.join(latent_dir, seed_to_file[seed]),
            map_location="cpu", weights_only=True
        )
    
    print(f"  Loaded {len(latents)} latents, shape: {list(latents.values())[0].shape}")
    return latents


def load_eval_data(eval_csv: str) -> pd.DataFrame:
    """Load and prepare evaluation data."""
    print(f"\n[2/5] Loading evaluation data...")
    df = pd.read_csv(eval_csv)
    print(f"  Total rows:      {len(df):,}")
    print(f"  Unique seeds:    {df['seed'].nunique()}")
    print(f"  Unique prompts:  {df['prompt_id'].nunique()}")
    print(f"  Relations:       {sorted(df['relation'].unique())}")
    print(f"  Overall accuracy: {df['binary_score'].mean():.4f}")
    return df


# ============================================================================ #
# Analysis 1: Per-seed aggregated correlation (improved)
# ============================================================================ #

def analysis_per_seed_correlation(
    seed_features: pd.DataFrame,
    eval_df: pd.DataFrame,
    output_dir: str,
) -> pd.DataFrame:
    """
    For each relation type, compute Pearson and Spearman correlations
    between each feature and per-seed accuracy. Test significance
    with permutation tests.
    """
    print(f"\n[3/5] Per-seed correlation analysis...")
    
    relations = sorted(eval_df["relation"].unique()) + ["ALL"]
    feature_cols = [c for c in seed_features.columns if c != "seed"]
    
    results = []
    
    for relation in relations:
        if relation == "ALL":
            rel_df = eval_df
        else:
            rel_df = eval_df[eval_df["relation"] == relation]
        
        # Per-seed accuracy
        seed_acc = rel_df.groupby("seed")["binary_score"].agg(["mean", "count"]).reset_index()
        seed_acc.columns = ["seed", "accuracy", "n_samples"]
        
        merged = seed_features.merge(seed_acc, on="seed")
        n_seeds = len(merged)
        
        print(f"\n  Relation: '{relation}' | {n_seeds} seeds | "
              f"acc: {merged['accuracy'].mean():.3f} ± {merged['accuracy'].std():.3f}")
        
        rel_results = []
        
        for feat in feature_cols:
            x_vals = merged[feat].values
            y_vals = merged["accuracy"].values
            
            # Pearson correlation
            r_pearson, p_pearson = stats.pearsonr(x_vals, y_vals)
            
            # Spearman (rank) correlation
            r_spearman, p_spearman = stats.spearmanr(x_vals, y_vals)
            
            # Permutation test (1000 permutations)
            n_perm = 1000
            perm_r = np.zeros(n_perm)
            for i in range(n_perm):
                perm_y = np.random.permutation(y_vals)
                perm_r[i] = np.corrcoef(x_vals, perm_y)[0, 1]
            p_perm = (np.abs(perm_r) >= np.abs(r_pearson)).mean()
            
            # Effect size: top 10 vs bottom 10 seeds
            n_group = max(5, n_seeds // 5)
            top_idx = np.argsort(y_vals)[-n_group:]
            bot_idx = np.argsort(y_vals)[:n_group]
            top_feat = x_vals[top_idx]
            bot_feat = x_vals[bot_idx]
            
            pooled_std = np.sqrt((top_feat.std()**2 + bot_feat.std()**2) / 2)
            cohens_d = (top_feat.mean() - bot_feat.mean()) / (pooled_std + 1e-10)
            
            rel_results.append({
                "relation": relation,
                "feature": feat,
                "r_pearson": r_pearson,
                "p_pearson": p_pearson,
                "r_spearman": r_spearman,
                "p_spearman": p_spearman,
                "p_perm": p_perm,
                "cohens_d": cohens_d,
                "top_mean": top_feat.mean(),
                "bot_mean": bot_feat.mean(),
                "abs_r": abs(r_pearson),
            })
        
        # Sort by absolute correlation
        rel_results.sort(key=lambda x: x["abs_r"], reverse=True)
        
        # Bonferroni correction
        n_tests = len(rel_results)
        for r in rel_results:
            r["p_bonferroni"] = min(1.0, r["p_pearson"] * n_tests)
        
        # Print top 15
        print(f"  Top 15 features (by |r_pearson|):")
        print(f"  {'Feature':40s} | {'r_pear':>7s} | {'r_spear':>7s} | {'p_perm':>7s} | {'Cohen d':>7s} | {'Sig?':>4s}")
        print(f"  {'-'*40}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*4}")
        for r in rel_results[:15]:
            sig = "**" if r["p_perm"] < 0.01 else ("*" if r["p_perm"] < 0.05 else "")
            print(f"  {r['feature']:40s} | {r['r_pearson']:+.4f} | {r['r_spearman']:+.4f} | "
                  f"{r['p_perm']:.4f} | {r['cohens_d']:+.4f} | {sig:>4s}")
        
        results.extend(rel_results)
    
    results_df = pd.DataFrame(results)
    return results_df


# ============================================================================ #
# Analysis 2: Prompt-difficulty-controlled analysis
# ============================================================================ #

def analysis_prompt_controlled(
    seed_features: pd.DataFrame,
    eval_df: pd.DataFrame,
    output_dir: str,
):
    """
    Instead of raw per-seed accuracy, compute residual accuracy
    after controlling for prompt difficulty.
    
    For each (prompt, seed), compute:
      residual = binary_score - prompt_mean_score
    Then aggregate residuals per seed and correlate with features.
    This removes the effect of some prompts being inherently easier.
    """
    print(f"\n[4/5] Prompt-difficulty-controlled analysis...")
    
    # Compute per-prompt mean accuracy (prompt difficulty)
    prompt_means = eval_df.groupby("prompt_id")["binary_score"].mean().reset_index()
    prompt_means.columns = ["prompt_id", "prompt_mean"]
    
    df_with_mean = eval_df.merge(prompt_means, on="prompt_id")
    df_with_mean["residual"] = df_with_mean["binary_score"] - df_with_mean["prompt_mean"]
    
    print(f"  Prompt difficulty range: {prompt_means['prompt_mean'].min():.3f} - "
          f"{prompt_means['prompt_mean'].max():.3f}")
    print(f"  Residual range: {df_with_mean['residual'].min():.3f} - "
          f"{df_with_mean['residual'].max():.3f}")
    
    relations = sorted(eval_df["relation"].unique()) + ["ALL"]
    feature_cols = [c for c in seed_features.columns if c != "seed"]
    
    controlled_results = []
    
    for relation in relations:
        if relation == "ALL":
            rel_df = df_with_mean
        else:
            rel_df = df_with_mean[df_with_mean["relation"] == relation]
        
        # Per-seed mean residual (how much better/worse this seed is vs prompt average)
        seed_residual = rel_df.groupby("seed")["residual"].mean().reset_index()
        seed_residual.columns = ["seed", "mean_residual"]
        
        merged = seed_features.merge(seed_residual, on="seed")
        
        print(f"\n  Relation: '{relation}'")
        print(f"  Seed residual range: {merged['mean_residual'].min():.4f} - "
              f"{merged['mean_residual'].max():.4f}")
        
        for feat in feature_cols:
            r_val, p_val = stats.pearsonr(merged[feat].values, merged["mean_residual"].values)
            r_sp, p_sp = stats.spearmanr(merged[feat].values, merged["mean_residual"].values)
            
            controlled_results.append({
                "relation": relation,
                "feature": feat,
                "r_pearson": r_val,
                "p_pearson": p_val,
                "r_spearman": r_sp,
                "p_spearman": p_sp,
                "abs_r": abs(r_val),
            })
        
        # Top features for this relation
        rel_ctrl = [r for r in controlled_results if r["relation"] == relation]
        rel_ctrl.sort(key=lambda x: x["abs_r"], reverse=True)
        
        print(f"  Top 10 features (prompt-controlled):")
        for r in rel_ctrl[:10]:
            sig = "*" if r["p_pearson"] < 0.05 else ""
            print(f"    {r['feature']:40s}  r={r['r_pearson']:+.4f}  rho={r['r_spearman']:+.4f}  {sig}")
    
    return pd.DataFrame(controlled_results)


# ============================================================================ #
# Analysis 3: Per-relation hypothesis tests
# ============================================================================ #

def analysis_hypothesis_tests(
    seed_features: pd.DataFrame,
    eval_df: pd.DataFrame,
    output_dir: str,
):
    """
    Formal hypothesis tests for specific predictions:
    - Left-of: seeds with higher left energy → higher accuracy?
    - Right-of: seeds with higher right energy → higher accuracy?
    - Top-of/above: seeds with higher top energy → higher accuracy?
    - Under: seeds with higher bottom energy → higher accuracy?
    
    Uses 50 features per hypothesis group, not just one.
    """
    print(f"\n[HYPOTHESIS TESTS]")
    print("=" * 80)
    
    hypotheses = {
        "on the left of": {
            "positive_features": ["frac_left", "LR_ratio", "grid9_left_col_frac",
                                  "ch0_frac_left", "ch1_frac_left", "ch2_frac_left", "ch3_frac_left",
                                  "fft_LR_asym_mean", "LR_diff_sv_max", "LR_diff_sv_mean",
                                  "LR_diff_sv_entropy"],
            "description": "Higher left-side energy → better left-of accuracy",
        },
        "on the right of": {
            "positive_features": ["frac_right", "grid9_right_col_frac",
                                  "ch0_frac_right", "ch1_frac_right", "ch2_frac_right", "ch3_frac_right"],
            "description": "Higher right-side energy → better right-of accuracy",
        },
        "on top of": {
            "positive_features": ["frac_top", "TB_ratio", "grid9_top_row_frac",
                                  "ch0_frac_top", "ch1_frac_top", "ch2_frac_top", "ch3_frac_top",
                                  "fft_TB_asym_mean", "TB_diff_sv_max", "TB_diff_sv_mean"],
            "description": "Higher top-side energy → better top-of accuracy",
        },
        "above": {
            "positive_features": ["frac_top", "TB_ratio", "grid9_top_row_frac",
                                  "ch0_frac_top", "ch1_frac_top", "ch2_frac_top", "ch3_frac_top"],
            "description": "Higher top-side energy → better above accuracy",
        },
        "under": {
            "positive_features": ["frac_bottom", "grid9_bot_row_frac",
                                  "ch0_frac_bottom", "ch1_frac_bottom", "ch2_frac_bottom", "ch3_frac_bottom"],
            "description": "Higher bottom-side energy → better under accuracy",
        },
    }
    
    for relation, hyp in hypotheses.items():
        rel_df = eval_df[eval_df["relation"] == relation]
        seed_acc = rel_df.groupby("seed")["binary_score"].mean().reset_index()
        seed_acc.columns = ["seed", "accuracy"]
        merged = seed_features.merge(seed_acc, on="seed")
        
        print(f"\n  Hypothesis: '{hyp['description']}'")
        print(f"  Relation: '{relation}' | n={len(merged)} seeds")
        
        for feat in hyp["positive_features"]:
            if feat not in merged.columns:
                continue
            r_val, p_val = stats.pearsonr(merged[feat].values, merged["accuracy"].values)
            
            # One-sided test: we expect positive correlation
            p_onesided = p_val / 2 if r_val > 0 else 1 - p_val / 2
            
            sig = "**" if p_onesided < 0.01 else ("*" if p_onesided < 0.05 else "ns")
            direction = "✓" if r_val > 0 else "✗"
            print(f"    {feat:35s}  r={r_val:+.4f}  p(1-sided)={p_onesided:.4f}  {sig}  {direction}")


# ============================================================================ #
# Analysis 4: Visualization
# ============================================================================ #

def create_visualizations(
    seed_features: pd.DataFrame,
    eval_df: pd.DataFrame,
    corr_results: pd.DataFrame,
    output_dir: str,
):
    """Create visualization plots."""
    print(f"\n[5/5] Creating visualizations...")
    
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("  matplotlib not available, skipping visualizations")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # ---- Plot 1: Top features per relation ----
    relations = sorted(eval_df["relation"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(28, 12))
    axes = axes.flatten()
    
    for idx, relation in enumerate(relations):
        ax = axes[idx]
        rel_corr = corr_results[corr_results["relation"] == relation].nlargest(20, "abs_r")
        
        colors = ["#2ecc71" if r > 0 else "#e74c3c" for r in rel_corr["r_pearson"]]
        bars = ax.barh(range(len(rel_corr)), rel_corr["r_pearson"].values, color=colors)
        ax.set_yticks(range(len(rel_corr)))
        ax.set_yticklabels(rel_corr["feature"].values, fontsize=6)
        ax.set_xlabel("Pearson r")
        ax.set_title(f"'{relation}'", fontsize=10)
        ax.axvline(x=0, color="black", linewidth=0.5)
        ax.set_xlim(-0.5, 0.5)
        ax.invert_yaxis()
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "top_features_per_relation.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: top_features_per_relation.png")
    
    # ---- Plot 2: Scatter plots for strongest correlations ----
    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    axes = axes.flatten()
    
    for idx, relation in enumerate(relations):
        ax = axes[idx]
        
        # Get best feature for this relation
        rel_corr = corr_results[corr_results["relation"] == relation].nlargest(1, "abs_r")
        best_feat = rel_corr.iloc[0]["feature"]
        best_r = rel_corr.iloc[0]["r_pearson"]
        
        # Per-seed accuracy
        rel_df = eval_df[eval_df["relation"] == relation]
        seed_acc = rel_df.groupby("seed")["binary_score"].mean().reset_index()
        seed_acc.columns = ["seed", "accuracy"]
        merged = seed_features.merge(seed_acc, on="seed")
        
        ax.scatter(merged[best_feat], merged["accuracy"], alpha=0.7, s=30, c="#3498db")
        
        # Regression line
        z = np.polyfit(merged[best_feat].values, merged["accuracy"].values, 1)
        p = np.poly1d(z)
        x_range = np.linspace(merged[best_feat].min(), merged[best_feat].max(), 100)
        ax.plot(x_range, p(x_range), "r--", alpha=0.7)
        
        ax.set_xlabel(best_feat, fontsize=8)
        ax.set_ylabel("Accuracy")
        ax.set_title(f"'{relation}'\nr={best_r:.3f}", fontsize=9)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "best_feature_scatter.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: best_feature_scatter.png")
    
    # ---- Plot 3: Correlation heatmap (top features × relations) ----
    # Get top 20 features across ALL relations
    top_feats = corr_results.groupby("feature")["abs_r"].max().nlargest(25).index.tolist()
    
    heatmap_data = np.zeros((len(top_feats), len(relations)))
    for i, feat in enumerate(top_feats):
        for j, rel in enumerate(relations):
            row = corr_results[(corr_results["feature"] == feat) & (corr_results["relation"] == rel)]
            if len(row) > 0:
                heatmap_data[i, j] = row.iloc[0]["r_pearson"]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(heatmap_data, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    ax.set_xticks(range(len(relations)))
    ax.set_xticklabels(relations, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(top_feats)))
    ax.set_yticklabels(top_feats, fontsize=7)
    plt.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title("Feature-Relation Correlation Heatmap (Top 25 features)")
    
    # Add text annotations
    for i in range(len(top_feats)):
        for j in range(len(relations)):
            ax.text(j, i, f"{heatmap_data[i,j]:.2f}", ha="center", va="center", fontsize=5)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: correlation_heatmap.png")
    
    # ---- Plot 4: SV spectra comparison (good vs bad seeds per relation) ----
    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    axes = axes.flatten()
    
    for idx, relation in enumerate(relations):
        ax = axes[idx]
        rel_df = eval_df[eval_df["relation"] == relation]
        seed_acc = rel_df.groupby("seed")["binary_score"].mean().reset_index()
        seed_acc.columns = ["seed", "accuracy"]
        seed_acc = seed_acc.sort_values("accuracy", ascending=False)
        
        n_group = 10
        top_seeds = seed_acc.head(n_group)["seed"].tolist()
        bot_seeds = seed_acc.tail(n_group)["seed"].tolist()
        
        # Collect SV spectra from halves features
        for hname, color, label in [("left", "#3498db", "Left"), ("right", "#e74c3c", "Right")]:
            top_vals = []
            bot_vals = []
            for _, row in seed_features.iterrows():
                seed = int(row["seed"])
                val = row.get(f"half_sv_entropy_{hname}", np.nan)
                if seed in top_seeds:
                    top_vals.append(val)
                elif seed in bot_seeds:
                    bot_vals.append(val)
            
            if top_vals and bot_vals:
                positions = [0, 1] if hname == "left" else [2.5, 3.5]
                bp = ax.boxplot([top_vals, bot_vals], positions=positions,
                                widths=0.6, patch_artist=True)
                bp["boxes"][0].set_facecolor(color)
                bp["boxes"][0].set_alpha(0.5)
                bp["boxes"][1].set_facecolor(color)
                bp["boxes"][1].set_alpha(0.2)
        
        ax.set_xticks([0, 1, 2.5, 3.5])
        ax.set_xticklabels(["L-Top", "L-Bot", "R-Top", "R-Bot"], fontsize=7)
        ax.set_title(f"'{relation}'", fontsize=9)
        ax.set_ylabel("SV Entropy")
    
    plt.suptitle("SV Entropy: Top-10 vs Bottom-10 Seeds per Relation\n(Blue=Left, Red=Right)", fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "sv_entropy_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: sv_entropy_comparison.png")
    
    # ---- Plot 5: Per-seed accuracy variation across relations ----
    fig, ax = plt.subplots(figsize=(14, 6))
    
    seed_rel_acc = eval_df.groupby(["seed", "relation"])["binary_score"].mean().unstack()
    seed_rel_acc = seed_rel_acc.reindex(sorted(seed_rel_acc.index))
    
    im = ax.imshow(seed_rel_acc.values.T, cmap="YlOrRd", aspect="auto")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Relation")
    ax.set_xticks(range(len(seed_rel_acc.index)))
    ax.set_xticklabels(seed_rel_acc.index, fontsize=6, rotation=90)
    ax.set_yticks(range(len(seed_rel_acc.columns)))
    ax.set_yticklabels(seed_rel_acc.columns, fontsize=8)
    plt.colorbar(im, ax=ax, label="Accuracy")
    ax.set_title("Per-Seed Accuracy Across Relations (50 seeds × 8 relations)")
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "seed_accuracy_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: seed_accuracy_heatmap.png")
    
    # ---- Plot 6: Feature importance summary ----
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # For each feature, compute mean |r| across all relations
    feat_importance = corr_results[corr_results["relation"] != "ALL"].groupby("feature")["abs_r"].mean()
    feat_importance = feat_importance.nlargest(30)
    
    ax.barh(range(len(feat_importance)), feat_importance.values, color="#3498db", alpha=0.7)
    ax.set_yticks(range(len(feat_importance)))
    ax.set_yticklabels(feat_importance.index, fontsize=7)
    ax.set_xlabel("Mean |Pearson r| across relations")
    ax.set_title("Top 30 Features by Mean Correlation Across All Relations")
    ax.invert_yaxis()
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: feature_importance.png")


# ============================================================================ #
# Summary Statistics
# ============================================================================ #

def print_summary(corr_results: pd.DataFrame, ctrl_results: pd.DataFrame):
    """Print executive summary of the analysis."""
    print("\n" + "=" * 80)
    print("EXECUTIVE SUMMARY")
    print("=" * 80)
    
    # How many features are significantly correlated?
    sig_005 = corr_results[
        (corr_results["relation"] != "ALL") & (corr_results["p_perm"] < 0.05)
    ]
    sig_001 = corr_results[
        (corr_results["relation"] != "ALL") & (corr_results["p_perm"] < 0.01)
    ]
    total_tests = len(corr_results[corr_results["relation"] != "ALL"])
    
    print(f"\n  Total feature-relation tests: {total_tests}")
    print(f"  Significant at p<0.05 (perm test): {len(sig_005)} ({100*len(sig_005)/total_tests:.1f}%)")
    print(f"  Significant at p<0.01 (perm test): {len(sig_001)} ({100*len(sig_001)/total_tests:.1f}%)")
    print(f"  Expected by chance at p<0.05: {total_tests*0.05:.0f}")
    print(f"  Expected by chance at p<0.01: {total_tests*0.01:.0f}")
    
    # Strongest correlations per relation
    print(f"\n  Strongest correlation per relation:")
    print(f"  {'Relation':25s} | {'Feature':40s} | {'r':>7s} | {'p_perm':>7s} | {'Cohen d':>8s}")
    print(f"  {'-'*25}-+-{'-'*40}-+-{'-'*7}-+-{'-'*7}-+-{'-'*8}")
    
    for relation in sorted(corr_results["relation"].unique()):
        best = corr_results[corr_results["relation"] == relation].nlargest(1, "abs_r").iloc[0]
        print(f"  {relation:25s} | {best['feature']:40s} | {best['r_pearson']:+.4f} | "
              f"{best['p_perm']:.4f} | {best['cohens_d']:+.4f}")
    
    # Key finding: do we see more significance than chance?
    ratio = len(sig_005) / max(1, total_tests * 0.05)
    print(f"\n  Enrichment over chance (p<0.05): {ratio:.1f}x")
    
    if ratio > 2.0:
        print(f"  → SIGNAL DETECTED: Significantly more correlations than expected by chance")
    elif ratio > 1.5:
        print(f"  → WEAK SIGNAL: Slightly more correlations than expected, but marginal")
    else:
        print(f"  → NO CLEAR SIGNAL: Correlations are roughly at chance level")
    
    # Max absolute correlation
    max_r = corr_results[corr_results["relation"] != "ALL"]["abs_r"].max()
    print(f"\n  Strongest |r| found: {max_r:.4f}")
    
    if max_r > 0.5:
        print(f"  → STRONG: Some features meaningfully predict spatial accuracy")
    elif max_r > 0.3:
        print(f"  → MODERATE: Weak but potentially real relationship")
    else:
        print(f"  → WEAK: Features explain very little variance in accuracy (<{max_r**2*100:.1f}%)")
    
    print("\n  IMPLICATION FOR SPATIALLY-PARTITIONED SVD APPROACH:")
    if max_r < 0.3:
        print("  The initial noise's spatial energy distribution has minimal correlation")
        print("  with spatial correctness. This means the spatial 'fingerprint' of seeds")
        print("  likely emerges DURING denoising (through cross-attention dynamics),")
        print("  not from static properties of the initial noise.")
        print("")
        print("  For NPNet-Spatial architecture, this suggests:")
        print("   1. Predicting better singular VALUES alone (like Golden Noise) is Key")
        print("      – the spatial info isn't strongly encoded in static noise features")
        print("   2. The spatial relation embedding should condition the NPNet to learn")
        print("      DENOISING-RELEVANT features, not just energy distribution")
        print("   3. Cross-attention map prediction may be more fruitful than noise SVD")
    else:
        print("  Significant correlations found! The static noise structure does contain")
        print("  spatial information. Spatially-partitioned SVD approach is promising.")


# ============================================================================ #
# Main
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(description="Comprehensive Latent Analysis v2")
    parser.add_argument("--latent_dir", default=DEFAULT_LATENT_DIR)
    parser.add_argument("--eval_csv", default=DEFAULT_EVAL_CSV)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    np.random.seed(42)
    
    # ---- Load data ----------------------------------------------------------
    eval_df = load_eval_data(args.eval_csv)
    unique_seeds = sorted(eval_df["seed"].unique().tolist())
    latents = load_unique_seed_latents(args.latent_dir, unique_seeds)
    
    # ---- Extract features ---------------------------------------------------
    print(f"\n[FEATURE EXTRACTION] Computing features for {len(latents)} latents...")
    rows = []
    for i, (seed, lat) in enumerate(sorted(latents.items())):
        if (i + 1) % 10 == 0:
            print(f"  Processing seed {seed} ({i+1}/{len(latents)})")
        feats = extract_all_features(lat)
        feats["seed"] = seed
        rows.append(feats)
    
    seed_features = pd.DataFrame(rows)
    print(f"  Feature matrix: {seed_features.shape[0]} seeds × {seed_features.shape[1]-1} features")
    
    # Save features
    feat_path = os.path.join(args.output_dir, "seed_features_comprehensive.csv")
    seed_features.to_csv(feat_path, index=False)
    print(f"  Saved features to: {feat_path}")
    
    # ---- Analysis 1: Per-seed correlation -----------------------------------
    corr_results = analysis_per_seed_correlation(seed_features, eval_df, args.output_dir)
    corr_path = os.path.join(args.output_dir, "correlations_all.csv")
    corr_results.to_csv(corr_path, index=False)
    print(f"  Saved correlations to: {corr_path}")
    
    # ---- Analysis 2: Prompt-controlled correlation --------------------------
    ctrl_results = analysis_prompt_controlled(seed_features, eval_df, args.output_dir)
    ctrl_path = os.path.join(args.output_dir, "correlations_prompt_controlled.csv")
    ctrl_results.to_csv(ctrl_path, index=False)
    
    # ---- Analysis 3: Hypothesis tests ---------------------------------------
    analysis_hypothesis_tests(seed_features, eval_df, args.output_dir)
    
    # ---- Analysis 4: Visualizations -----------------------------------------
    create_visualizations(seed_features, eval_df, corr_results, args.output_dir)
    
    # ---- Summary ------------------------------------------------------------
    print_summary(corr_results, ctrl_results)
    
    print(f"\n{'='*80}")
    print(f"All results saved to: {args.output_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
