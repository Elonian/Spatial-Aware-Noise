#!/usr/bin/env python3
"""
Quadrant SVD Analysis of Initial Noise Latents
===============================================
Analyzes whether spatial correctness correlates with the SVD energy
distribution across spatial quadrants of the initial noise.

Key idea:
  - Each seed produces a unique initial noise latent [1, 4, 128, 128]
  - We partition the latent into 4 spatial quadrants (TL, TR, BL, BR)
  - We compute SVD per quadrant and measure energy distribution
  - We correlate these features with per-seed, per-relation accuracy
    from the evaluation CSV

The hypothesis is that seeds good for "left of" have more SVD energy
in the left quadrants, seeds good for "on top of" have more energy
in the top quadrants, etc.
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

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
    "spatial_seed_generation/SDXL_spatial_seeds/analysis"
)


# ============================================================================ #
# Step 1: Load one latent per unique seed
# ============================================================================ #
def load_unique_seed_latents(latent_dir: str, seeds: list[int]) -> dict[int, torch.Tensor]:
    """
    Load one latent file per unique seed. Since all prompts with the same
    seed produce identical initial noise, we only need one file per seed.
    
    Returns: dict mapping seed -> latent tensor [1, 4, H, W]
    """
    print(f"Loading latents for {len(seeds)} unique seeds from {latent_dir}")
    
    # List a subset of files to find one per seed
    all_files = os.listdir(latent_dir)
    
    # Build a quick lookup: seed -> first matching filename
    seed_to_file = {}
    for fname in all_files:
        if not fname.endswith(".pt"):
            continue
        # Parse: {prompt_text}_{prompt_id}_{seed}.pt
        name_no_ext = fname[:-3]  # strip .pt
        parts = name_no_ext.rsplit("_", 2)
        if len(parts) < 3:
            continue
        try:
            seed = int(parts[2])
        except ValueError:
            continue
        if seed in seeds and seed not in seed_to_file:
            seed_to_file[seed] = fname
        if len(seed_to_file) == len(seeds):
            break  # found all seeds
    
    # Load the latents
    latents = {}
    for seed in sorted(seeds):
        if seed not in seed_to_file:
            print(f"  WARNING: No latent file found for seed {seed}")
            continue
        fpath = os.path.join(latent_dir, seed_to_file[seed])
        latent = torch.load(fpath, map_location="cpu", weights_only=True)
        latents[seed] = latent
    
    print(f"  Loaded {len(latents)} latents, shape: {list(latents.values())[0].shape}")
    return latents


# ============================================================================ #
# Step 2: Quadrant SVD decomposition
# ============================================================================ #
def compute_quadrant_svd(latent: torch.Tensor) -> dict:
    """
    Partition latent [1, 4, H, W] into 4 spatial quadrants, compute SVD
    for each, and return energy metrics.
    
    Quadrants:
      TL = [:, :, :H//2, :W//2]    TR = [:, :, :H//2, W//2:]
      BL = [:, :, H//2:, :W//2]    BR = [:, :, H//2:, W//2:]
    
    For SVD, we reshape each quadrant [4, h, w] -> [4*h, w] (keeping
    spatial structure) and compute SVD.
    """
    x = latent.squeeze(0).float()  # [4, H, W]
    C, H, W = x.shape
    h2, w2 = H // 2, W // 2
    
    quadrants = {
        "TL": x[:, :h2, :w2],      # [4, H//2, W//2]
        "TR": x[:, :h2, w2:],
        "BL": x[:, h2:, :w2],
        "BR": x[:, h2:, w2:],
    }
    
    # Also do full-latent SVD for comparison
    full_2d = x.reshape(C * H, W)  # [4*128, 128] = [512, 128]
    
    results = {}
    
    for name, quad in quadrants.items():
        # Reshape to 2D: [4 * H//2, W//2] = [256, 64]
        c, h, w = quad.shape
        quad_2d = quad.reshape(c * h, w)
        
        # SVD
        U, S, Vh = torch.linalg.svd(quad_2d, full_matrices=False)
        
        # Energy = sum of squared singular values
        energy = (S ** 2).sum().item()
        
        # Store singular values and energy
        results[name] = {
            "S": S.numpy(),
            "energy": energy,
            "S_top5": S[:5].numpy(),     # top 5 singular values
            "S_top10": S[:10].numpy(),   # top 10 singular values
            "S_ratio_top5": (S[:5] ** 2).sum().item() / energy if energy > 0 else 0,
            "S_ratio_top10": (S[:10] ** 2).sum().item() / energy if energy > 0 else 0,
        }
    
    # Full latent SVD
    U_full, S_full, Vh_full = torch.linalg.svd(full_2d, full_matrices=False)
    full_energy = (S_full ** 2).sum().item()
    results["FULL"] = {
        "S": S_full.numpy(),
        "energy": full_energy,
        "S_top5": S_full[:5].numpy(),
        "S_top10": S_full[:10].numpy(),
        "S_ratio_top5": (S_full[:5] ** 2).sum().item() / full_energy if full_energy > 0 else 0,
        "S_ratio_top10": (S_full[:10] ** 2).sum().item() / full_energy if full_energy > 0 else 0,
    }
    
    # Compute aggregate spatial energy fractions
    total_energy = sum(results[q]["energy"] for q in ["TL", "TR", "BL", "BR"])
    
    results["fractions"] = {
        "frac_TL": results["TL"]["energy"] / total_energy,
        "frac_TR": results["TR"]["energy"] / total_energy,
        "frac_BL": results["BL"]["energy"] / total_energy,
        "frac_BR": results["BR"]["energy"] / total_energy,
        "frac_left":   (results["TL"]["energy"] + results["BL"]["energy"]) / total_energy,
        "frac_right":  (results["TR"]["energy"] + results["BR"]["energy"]) / total_energy,
        "frac_top":    (results["TL"]["energy"] + results["TR"]["energy"]) / total_energy,
        "frac_bottom": (results["BL"]["energy"] + results["BR"]["energy"]) / total_energy,
        "left_right_ratio": (
            (results["TL"]["energy"] + results["BL"]["energy"]) /
            (results["TR"]["energy"] + results["BR"]["energy"])
        ) if (results["TR"]["energy"] + results["BR"]["energy"]) > 0 else float("inf"),
        "top_bottom_ratio": (
            (results["TL"]["energy"] + results["TR"]["energy"]) /
            (results["BL"]["energy"] + results["BR"]["energy"])
        ) if (results["BL"]["energy"] + results["BR"]["energy"]) > 0 else float("inf"),
    }
    
    return results


# ============================================================================ #
# Step 3: Per-channel quadrant analysis
# ============================================================================ #
def compute_per_channel_quadrant_svd(latent: torch.Tensor) -> dict:
    """
    Analyze each of the 4 latent channels separately.
    Each channel is [H, W], partition into 4 quadrants of [H//2, W//2].
    """
    x = latent.squeeze(0).float()  # [4, H, W]
    C, H, W = x.shape
    h2, w2 = H // 2, W // 2
    
    channel_results = {}
    for c in range(C):
        ch = x[c]  # [H, W]
        quadrants = {
            "TL": ch[:h2, :w2],
            "TR": ch[:h2, w2:],
            "BL": ch[h2:, :w2],
            "BR": ch[h2:, w2:],
        }
        
        ch_res = {}
        for qname, quad in quadrants.items():
            U, S, Vh = torch.linalg.svd(quad, full_matrices=False)
            energy = (S ** 2).sum().item()
            ch_res[qname] = {"energy": energy, "S": S.numpy()}
        
        total = sum(ch_res[q]["energy"] for q in ["TL", "TR", "BL", "BR"])
        ch_res["frac_left"] = (ch_res["TL"]["energy"] + ch_res["BL"]["energy"]) / total
        ch_res["frac_right"] = (ch_res["TR"]["energy"] + ch_res["BR"]["energy"]) / total
        ch_res["frac_top"] = (ch_res["TL"]["energy"] + ch_res["TR"]["energy"]) / total
        ch_res["frac_bottom"] = (ch_res["BL"]["energy"] + ch_res["BR"]["energy"]) / total
        
        channel_results[f"ch{c}"] = ch_res
    
    return channel_results


# ============================================================================ #
# Step 4: Per-seed singular value analysis (across quadrants)
# ============================================================================ #
def compute_sv_profile_per_quadrant(latent: torch.Tensor, top_k: int = 20) -> dict:
    """
    For each quadrant, compute top-k singular values and their cumulative
    energy percentages to see where energy is concentrated.
    """
    x = latent.squeeze(0).float()
    C, H, W = x.shape
    h2, w2 = H // 2, W // 2
    
    quadrants = {
        "TL": x[:, :h2, :w2],
        "TR": x[:, :h2, w2:],
        "BL": x[:, h2:, :w2],
        "BR": x[:, h2:, w2:],
    }
    
    profiles = {}
    for qname, quad in quadrants.items():
        c, h, w = quad.shape
        quad_2d = quad.reshape(c * h, w)
        U, S, Vh = torch.linalg.svd(quad_2d, full_matrices=False)
        total_energy = (S ** 2).sum().item()
        
        cumulative = np.cumsum((S.numpy() ** 2)) / total_energy
        profiles[qname] = {
            "top_k_sv": S[:top_k].numpy(),
            "cumulative_energy": cumulative[:top_k],
        }
    
    return profiles


# ============================================================================ #
# Step 5: Build seed-level feature matrix and correlate with eval results
# ============================================================================ #
def build_seed_accuracy_table(eval_csv: str) -> pd.DataFrame:
    """
    From the merged eval CSV, compute per-(seed, relation) accuracy.
    Returns DataFrame with columns: seed, relation, accuracy, n_correct, n_total
    """
    print(f"Loading eval CSV: {eval_csv}")
    df = pd.read_csv(eval_csv)
    print(f"  Total rows: {len(df)}")
    print(f"  Relations: {df['relation'].unique()}")
    
    # Per (seed, relation) accuracy
    acc = df.groupby(["seed", "relation"]).agg(
        n_correct=("binary_score", "sum"),
        n_total=("binary_score", "count"),
    ).reset_index()
    acc["accuracy"] = acc["n_correct"] / acc["n_total"]
    
    # Also per-seed overall accuracy
    overall = df.groupby("seed").agg(
        n_correct=("binary_score", "sum"),
        n_total=("binary_score", "count"),
    ).reset_index()
    overall["accuracy"] = overall["n_correct"] / overall["n_total"]
    overall["relation"] = "ALL"
    
    acc = pd.concat([acc, overall], ignore_index=True)
    
    return acc


def build_seed_feature_matrix(
    latents: dict[int, torch.Tensor],
) -> pd.DataFrame:
    """
    Compute SVD quadrant features for each seed.
    Returns DataFrame: one row per seed with energy fraction columns.
    """
    rows = []
    for seed in sorted(latents.keys()):
        latent = latents[seed]
        
        # Quadrant SVD (all 4 channels combined)
        svd_res = compute_quadrant_svd(latent)
        fracs = svd_res["fractions"]
        
        # Per-channel analysis
        ch_res = compute_per_channel_quadrant_svd(latent)
        
        row = {"seed": seed}
        
        # Add combined-channel fractions
        for k, v in fracs.items():
            row[k] = v
        
        # Add per-quadrant energy (absolute)
        for q in ["TL", "TR", "BL", "BR", "FULL"]:
            row[f"energy_{q}"] = svd_res[q]["energy"]
            row[f"S_ratio_top5_{q}"] = svd_res[q]["S_ratio_top5"]
            row[f"S_ratio_top10_{q}"] = svd_res[q]["S_ratio_top10"]
        
        # Add per-channel fractions
        for ch_name, ch_data in ch_res.items():
            row[f"{ch_name}_frac_left"] = ch_data["frac_left"]
            row[f"{ch_name}_frac_right"] = ch_data["frac_right"]
            row[f"{ch_name}_frac_top"] = ch_data["frac_top"]
            row[f"{ch_name}_frac_bottom"] = ch_data["frac_bottom"]
        
        rows.append(row)
    
    return pd.DataFrame(rows)


def correlation_analysis(
    seed_features: pd.DataFrame,
    seed_accuracy: pd.DataFrame,
    output_dir: str,
):
    """
    Merge features with accuracy and compute correlations.
    Tests the hypotheses:
      - Good "left of" seeds have higher frac_left?
      - Good "on top of" seeds have higher frac_top?
      - etc.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Map from relation names to relevant SVD features
    relation_to_feature = {
        "on the left of": ("frac_left", "frac_right"),
        "on the right of": ("frac_right", "frac_left"),
        "on top of": ("frac_top", "frac_bottom"),
        "above": ("frac_top", "frac_bottom"),
        "under": ("frac_bottom", "frac_top"),
        "behind": None,  # no clear quadrant hypothesis
        "in front of": None,
        "next to": None,
    }
    
    print("\n" + "=" * 80)
    print("CORRELATION ANALYSIS: Quadrant SVD Energy vs. Spatial Accuracy")
    print("=" * 80)
    
    all_results = []
    
    for relation in seed_accuracy["relation"].unique():
        rel_acc = seed_accuracy[seed_accuracy["relation"] == relation][["seed", "accuracy"]]
        merged = seed_features.merge(rel_acc, on="seed")
        
        if len(merged) == 0:
            continue
        
        print(f"\n--- Relation: '{relation}' ({len(merged)} seeds) ---")
        print(f"  Accuracy range: {merged['accuracy'].min():.3f} - {merged['accuracy'].max():.3f}")
        print(f"  Accuracy mean:  {merged['accuracy'].mean():.3f}")
        
        # Compute correlation with ALL features
        feature_cols = [c for c in seed_features.columns if c != "seed"]
        correlations = {}
        for feat in feature_cols:
            corr = merged["accuracy"].corr(merged[feat])
            correlations[feat] = corr
        
        # Sort by absolute correlation
        sorted_corrs = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
        
        print(f"  Top 10 correlated features:")
        for feat, corr in sorted_corrs[:10]:
            print(f"    {feat:30s}  r = {corr:+.4f}")
            all_results.append({
                "relation": relation,
                "feature": feat,
                "correlation": corr,
            })
        
        # If we have a hypothesis for this relation, test it specifically
        if relation in relation_to_feature and relation_to_feature[relation] is not None:
            pos_feat, neg_feat = relation_to_feature[relation]
            pos_corr = correlations.get(pos_feat, float("nan"))
            neg_corr = correlations.get(neg_feat, float("nan"))
            print(f"\n  Hypothesis test for '{relation}':")
            print(f"    Expected positive:  {pos_feat:20s}  r = {pos_corr:+.4f}")
            print(f"    Expected negative:  {neg_feat:20s}  r = {neg_corr:+.4f}")
            
            # Also compare top/bottom accuracy seeds
            n_top = max(5, len(merged) // 5)
            top_seeds = merged.nlargest(n_top, "accuracy")
            bot_seeds = merged.nsmallest(n_top, "accuracy")
            
            print(f"\n  Top-{n_top} seeds (highest accuracy) vs Bottom-{n_top}:")
            print(f"    {'Feature':30s} | {'Top mean':>10s} | {'Bottom mean':>10s} | {'Diff':>10s}")
            print(f"    {'-'*30}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}")
            for feat in [pos_feat, neg_feat, "left_right_ratio", "top_bottom_ratio"]:
                if feat in merged.columns:
                    t_mean = top_seeds[feat].mean()
                    b_mean = bot_seeds[feat].mean()
                    print(f"    {feat:30s} | {t_mean:10.6f} | {b_mean:10.6f} | {t_mean-b_mean:+10.6f}")
    
    # Save all correlation results
    corr_df = pd.DataFrame(all_results)
    corr_path = os.path.join(output_dir, "quadrant_svd_correlations.csv")
    corr_df.to_csv(corr_path, index=False)
    print(f"\nSaved correlation results to: {corr_path}")
    
    # Save seed feature matrix
    feat_path = os.path.join(output_dir, "seed_features.csv")
    seed_features.to_csv(feat_path, index=False)
    print(f"Saved seed features to: {feat_path}")
    
    # Save combined table (features + per-relation accuracy)
    pivot_acc = seed_accuracy.pivot_table(
        index="seed", columns="relation", values="accuracy"
    ).reset_index()
    pivot_acc.columns = [
        f"acc_{c}" if c != "seed" else c for c in pivot_acc.columns
    ]
    combined = seed_features.merge(pivot_acc, on="seed")
    combined_path = os.path.join(output_dir, "seed_features_with_accuracy.csv")
    combined.to_csv(combined_path, index=False)
    print(f"Saved combined features+accuracy to: {combined_path}")
    
    return corr_df


# ============================================================================ #
# Step 6: Extended analysis — per-index singular value comparison
# ============================================================================ #
def sv_index_analysis(
    latents: dict[int, torch.Tensor],
    seed_accuracy: pd.DataFrame,
    output_dir: str,
    relation: str = "on the left of",
    top_n: int = 10,
    bot_n: int = 10,
):
    """
    For a given relation, compare the singular value spectra of
    top-performing vs bottom-performing seeds, per quadrant.
    Tests whether specific SV indices differ between good and bad seeds.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    rel_acc = seed_accuracy[
        seed_accuracy["relation"] == relation
    ][["seed", "accuracy"]].sort_values("accuracy", ascending=False)
    
    top_seeds = rel_acc.head(top_n)["seed"].tolist()
    bot_seeds = rel_acc.tail(bot_n)["seed"].tolist()
    
    print(f"\n{'='*80}")
    print(f"SV INDEX ANALYSIS for '{relation}'")
    print(f"  Top-{top_n} seeds (acc={rel_acc.head(top_n)['accuracy'].mean():.3f}): {top_seeds}")
    print(f"  Bottom-{bot_n} seeds (acc={rel_acc.tail(bot_n)['accuracy'].mean():.3f}): {bot_seeds}")
    print(f"{'='*80}")
    
    quadrant_names = ["TL", "TR", "BL", "BR"]
    
    for qname in quadrant_names:
        # Collect SV vectors for top and bottom seeds in this quadrant
        sv_top_list = []
        sv_bot_list = []
        
        for seed in top_seeds:
            if seed not in latents:
                continue
            x = latents[seed].squeeze(0).float()
            C, H, W = x.shape
            h2, w2 = H // 2, W // 2
            q_map = {
                "TL": x[:, :h2, :w2], "TR": x[:, :h2, w2:],
                "BL": x[:, h2:, :w2], "BR": x[:, h2:, w2:]
            }
            quad = q_map[qname]
            c, h, w = quad.shape
            quad_2d = quad.reshape(c * h, w)
            _, S, _ = torch.linalg.svd(quad_2d, full_matrices=False)
            sv_top_list.append(S.numpy())
        
        for seed in bot_seeds:
            if seed not in latents:
                continue
            x = latents[seed].squeeze(0).float()
            C, H, W = x.shape
            h2, w2 = H // 2, W // 2
            q_map = {
                "TL": x[:, :h2, :w2], "TR": x[:, :h2, w2:],
                "BL": x[:, h2:, :w2], "BR": x[:, h2:, w2:]
            }
            quad = q_map[qname]
            c, h, w = quad.shape
            quad_2d = quad.reshape(c * h, w)
            _, S, _ = torch.linalg.svd(quad_2d, full_matrices=False)
            sv_bot_list.append(S.numpy())
        
        if not sv_top_list or not sv_bot_list:
            continue
        
        sv_top = np.stack(sv_top_list)  # [n_top, n_sv]
        sv_bot = np.stack(sv_bot_list)  # [n_bot, n_sv]
        
        mean_top = sv_top.mean(axis=0)
        mean_bot = sv_bot.mean(axis=0)
        diff = mean_top - mean_bot
        
        # Show top-20 SV indices with largest differences
        print(f"\n  Quadrant {qname}: SV comparison (top {min(20, len(diff))} indices)")
        print(f"  {'Index':>5s}  {'Top mean':>10s}  {'Bot mean':>10s}  {'Diff':>10s}  {'Rel%':>8s}")
        print(f"  {'-'*5}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*8}")
        
        # Sort by absolute difference
        sorted_idx = np.argsort(np.abs(diff))[::-1][:20]
        for idx in sorted_idx:
            rel_pct = (diff[idx] / mean_bot[idx] * 100) if mean_bot[idx] != 0 else 0
            print(
                f"  {idx:5d}  {mean_top[idx]:10.4f}  {mean_bot[idx]:10.4f}"
                f"  {diff[idx]:+10.4f}  {rel_pct:+7.2f}%"
            )


# ============================================================================ #
# Step 7: Halves analysis (left/right and top/bottom)
# ============================================================================ #
def halves_svd_analysis(
    latents: dict[int, torch.Tensor],
    seed_accuracy: pd.DataFrame,
    output_dir: str,
):
    """
    Instead of quadrants, split the latent into halves (left/right, top/bottom)
    and compare SVD spectra. This is a simpler test of the spatial hypothesis.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"HALVES SVD ANALYSIS")
    print(f"{'='*80}")
    
    rows = []
    for seed in sorted(latents.keys()):
        x = latents[seed].squeeze(0).float()  # [4, H, W]
        C, H, W = x.shape
        h2, w2 = H // 2, W // 2
        
        # Left half vs Right half
        left_half = x[:, :, :w2]     # [4, H, W//2]
        right_half = x[:, :, w2:]
        
        # Top half vs Bottom half
        top_half = x[:, :h2, :]      # [4, H//2, W]
        bottom_half = x[:, h2:, :]
        
        halves = {
            "left": left_half, "right": right_half,
            "top": top_half, "bottom": bottom_half,
        }
        
        row = {"seed": seed}
        for hname, half in halves.items():
            c, h, w = half.shape
            half_2d = half.reshape(c * h, w)
            _, S, _ = torch.linalg.svd(half_2d, full_matrices=False)
            energy = (S ** 2).sum().item()
            row[f"energy_{hname}"] = energy
            row[f"sv_max_{hname}"] = S[0].item()
            row[f"sv_mean_{hname}"] = S.mean().item()
            row[f"sv_std_{hname}"] = S.std().item()
            row[f"sv_top5_ratio_{hname}"] = (S[:5] ** 2).sum().item() / energy
        
        # Ratios
        row["energy_LR_ratio"] = row["energy_left"] / row["energy_right"]
        row["energy_TB_ratio"] = row["energy_top"] / row["energy_bottom"]
        row["sv_max_LR_diff"] = row["sv_max_left"] - row["sv_max_right"]
        row["sv_max_TB_diff"] = row["sv_max_top"] - row["sv_max_bottom"]
        
        rows.append(row)
    
    halves_df = pd.DataFrame(rows)
    
    # Correlate with per-relation accuracy
    relevant_relations = {
        "on the left of":  ("energy_LR_ratio", "sv_max_LR_diff"),
        "on the right of": ("energy_LR_ratio", "sv_max_LR_diff"),
        "on top of":       ("energy_TB_ratio", "sv_max_TB_diff"),
        "above":           ("energy_TB_ratio", "sv_max_TB_diff"),
        "under":           ("energy_TB_ratio", "sv_max_TB_diff"),
    }
    
    for relation, (feat1, feat2) in relevant_relations.items():
        rel_acc = seed_accuracy[
            seed_accuracy["relation"] == relation
        ][["seed", "accuracy"]]
        
        if len(rel_acc) == 0:
            continue
        
        merged = halves_df.merge(rel_acc, on="seed")
        corr1 = merged["accuracy"].corr(merged[feat1])
        corr2 = merged["accuracy"].corr(merged[feat2])
        
        print(f"\n  '{relation}':")
        print(f"    {feat1:25s}  r = {corr1:+.4f}")
        print(f"    {feat2:25s}  r = {corr2:+.4f}")
        
        # All feature correlations
        feat_cols = [c for c in halves_df.columns if c != "seed"]
        all_corrs = {f: merged["accuracy"].corr(merged[f]) for f in feat_cols}
        top_3 = sorted(all_corrs.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
        print(f"    Top 3 correlated features:")
        for feat, corr in top_3:
            print(f"      {feat:30s}  r = {corr:+.4f}")
    
    # Save
    halves_path = os.path.join(output_dir, "halves_svd_features.csv")
    halves_df.to_csv(halves_path, index=False)
    print(f"\n  Saved halves features to: {halves_path}")
    
    return halves_df


# ============================================================================ #
# Main
# ============================================================================ #
def main():
    parser = argparse.ArgumentParser(description="Quadrant SVD Analysis")
    parser.add_argument("--latent_dir", default=DEFAULT_LATENT_DIR)
    parser.add_argument("--eval_csv", default=DEFAULT_EVAL_CSV)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    
    # ---- Load eval data and get unique seeds --------------------------------
    seed_accuracy = build_seed_accuracy_table(args.eval_csv)
    unique_seeds = sorted(seed_accuracy["seed"].unique())
    print(f"Unique seeds from eval: {unique_seeds}")
    
    # ---- Load latents -------------------------------------------------------
    latents = load_unique_seed_latents(args.latent_dir, unique_seeds)
    
    # ---- Compute seed feature matrix ----------------------------------------
    print("\nComputing quadrant SVD features for each seed...")
    seed_features = build_seed_feature_matrix(latents)
    print(f"  Feature matrix shape: {seed_features.shape}")
    print(f"  Features: {list(seed_features.columns)}")
    
    # ---- Correlation analysis -----------------------------------------------
    corr_df = correlation_analysis(seed_features, seed_accuracy, args.output_dir)
    
    # ---- Halves analysis (simpler left/right, top/bottom) -------------------
    halves_df = halves_svd_analysis(latents, seed_accuracy, args.output_dir)
    
    # ---- Per-SV-index analysis for key relations ----------------------------
    for relation in ["on the left of", "on the right of", "on top of", "under", "above"]:
        if relation in seed_accuracy["relation"].values:
            sv_index_analysis(
                latents, seed_accuracy, args.output_dir,
                relation=relation, top_n=10, bot_n=10,
            )
    
    print(f"\n{'='*80}")
    print(f"Analysis complete! Results saved to: {args.output_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
