#!/usr/bin/env python3
"""
NPNet Inference — Generate images using a trained NPNet checkpoint.

For each (prompt, seed) pair:
  1. Create x_T exactly as generate_spatial_seeds.py does
  2. Run x_T through NPNet to produce golden_noise
  3. Save both (x_T, golden_noise) as an NPZ file
  4. Save golden_noise as a .pt latent
  5. Feed golden_noise into the SDXL pipeline to produce the final image

Accepts a YAML config file with all SDXL / seed / path information, plus
NPNet-specific fields for checkpoint path and model resolution.

Usage:
    python scripts/npnet_inference.py \\
        --config configs/pipelines/sdxl/npnet_inference_example.yml \\
        --prompt_start 0 --prompt_end 10
"""

# ──────────────────────────────────────────────────────────────────────────── #
# Imports
# ──────────────────────────────────────────────────────────────────────────── #

import os
import sys
import gc
import re
import json
import copy
import argparse
import time
import datetime
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Make sure the repo root is on sys.path so local imports work
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
# Also add spatialNet so the model/ and solver/ modules are importable
SPATIALNET_ROOT = os.path.join(REPO_ROOT, "scripts", "spatialNet")
sys.path.insert(0, SPATIALNET_ROOT)

import yaml
import numpy as np
import pandas as pd
import torch
import einops
from PIL import Image
from tqdm import tqdm

# Local pipeline imports (for SDXL denoising)
from pipelines.sdxl import CustomStableDiffusionXLPipeline
from pipelines.sd import CustomStableDiffusionPipeline
from pipelines.pixart_sigma import CustomPixArtSigmaPipeline
from pipelines.sd3 import CustomStableDiffusion3Pipeline

from diffusers import (
    DDIMScheduler,
    EulerDiscreteScheduler,
    FlowMatchEulerDiscreteScheduler,
    FlowMatchHeunDiscreteScheduler,
)
from diffusers.models.normalization import AdaGroupNorm

# NPNet model components (from spatialNet/)
from model import NoiseTransformer, SVDNoiseUnet_wo_attention


# ──────────────────────────────────────────────────────────────────────────── #
# Constants
# ──────────────────────────────────────────────────────────────────────────── #

PIPELINE_CLS = {
    "sdxl": CustomStableDiffusionXLPipeline,
    "sd":   CustomStableDiffusionPipeline,
    "pixart_sigma": CustomPixArtSigmaPipeline,
    "sd3":  CustomStableDiffusion3Pipeline,
}

DEFAULT_MODEL_IDS = {
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sd":   "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "pixart_sigma": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
    "sd3":  "stabilityai/stable-diffusion-3-medium-diffusers",
}

SCHEDULER_MAP = {
    "EulerDiscrete":            EulerDiscreteScheduler,
    "DDIM":                     DDIMScheduler,
    "FlowMatchEulerDiscrete":   FlowMatchEulerDiscreteScheduler,
    "FlowMatchHeunDiscrete":    FlowMatchHeunDiscreteScheduler,
}


# ──────────────────────────────────────────────────────────────────────────── #
# Helpers
# ──────────────────────────────────────────────────────────────────────────── #

def get_seed_generator(seed: int, device: str = "cpu") -> torch.Generator:
    """Return a seeded torch Generator (on CPU for reproducibility)."""
    return torch.Generator(device=device).manual_seed(seed)


def _sanitize_prompt(prompt: str, max_len: int = 60) -> str:
    """Turn a prompt into a filesystem-safe slug."""
    slug = prompt.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug[:max_len].rstrip("_")


def build_filename(prompt: str, prompt_id: int, seed: int) -> str:
    """Canonical filename stem: {prompt_slug}_{promptid}_{seed}."""
    slug = _sanitize_prompt(prompt, max_len=60)
    return f"{slug}_{prompt_id}_{seed}"


def write_log_entry(log_path, *, prompt_idx, seed, prompt, negative_prompt,
                    image_path, latent_path, status, elapsed_sec, extra=None):
    """Append one structured log entry after each generation."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write("\n" + "=" * 72 + "\n")
        f.write(f"  Timestamp          : {timestamp}\n")
        f.write(f"  Status             : {status}\n")
        f.write(f"  Prompt Index       : {prompt_idx}\n")
        f.write(f"  Seed               : {seed}\n")
        f.write(f"  Positive Prompt    : {prompt}\n")
        f.write(f"  Negative Prompt    : {negative_prompt}\n")
        f.write(f"  Image Saved To     : {image_path}\n")
        f.write(f"  Latent Saved To    : {latent_path}\n")
        f.write(f"  Elapsed (sec)      : {elapsed_sec:.2f}\n")
        if extra:
            for k, v in extra.items():
                f.write(f"  {k:<20s}: {v}\n")
        f.write("=" * 72 + "\n")


# ──────────────────────────────────────────────────────────────────────────── #
# NPNet model wrapper
# ──────────────────────────────────────────────────────────────────────────── #

class NPNet:
    """
    Wraps the three NPNet sub-modules (SVD branch, Transformer branch,
    AdaGroupNorm text embedding) and the two trainable scalars (alpha, beta).

    Checkpoint keys expected:
        "unet_svd"       — SVDNoiseUnet_wo_attention state dict
        "unet_embedding" — NoiseTransformer state dict
        "embeeding"      — AdaGroupNorm state dict   (note: original typo preserved)
        "alpha"          — scalar tensor
        "beta"           — scalar tensor
    """

    def __init__(self, checkpoint_path: str, resolution: int, device: torch.device):
        self.device = device
        self.resolution = resolution

        # ── Instantiate sub-modules ────────────────────────────────── #
        self.unet_svd = SVDNoiseUnet_wo_attention(
            in_channels=4, out_channels=4, resolution=resolution
        ).to(device).to(torch.float32)

        self.unet_embedding = NoiseTransformer(
            resolution=resolution, channels=4
        ).to(device).to(torch.float32)

        # AdaGroupNorm: embedding_dim = 2048 * 77 = 157696, out_dim = 4, num_groups = 1
        self.text_embedding = AdaGroupNorm(
            2048 * 77, 4, 1, eps=1e-6
        ).to(device).to(torch.float32)

        # ── Load checkpoint ────────────────────────────────────────── #
        ckpt = torch.load(checkpoint_path, map_location=device)
        self.unet_svd.load_state_dict(ckpt["unet_svd"])
        self.unet_embedding.load_state_dict(ckpt["unet_embedding"])
        self.text_embedding.load_state_dict(ckpt["embeeding"])   # original key has typo
        self._alpha = ckpt["alpha"].to(device)
        self._beta = ckpt["beta"].to(device)

        # ── Switch to eval mode ───────────────────────────────────── #
        self.unet_svd.eval()
        self.unet_embedding.eval()
        self.text_embedding.eval()

        print(f"[NPNet] Loaded checkpoint: {checkpoint_path}")
        print(f"[NPNet] alpha={self._alpha.item():.6e}  beta={self._beta.item():.6e}  "
              f"sigma(alpha)={torch.sigmoid(self._alpha).item():.6f}")
        print(f"[NPNet] resolution={resolution}  latent shape=(1, 4, {resolution}, {resolution})")

    @torch.no_grad()
    def forward(self, x_T: torch.Tensor, prompt_embeds_flat: torch.Tensor) -> torch.Tensor:
        """
        Transform a random noise x_T into golden noise.

        Args:
            x_T:                (B, 4, H, W) random latent in float32
            prompt_embeds_flat: (B, 2048*77) flattened SDXL prompt embeddings in float32

        Returns:
            golden_noise: (B, 4, H, W) in float32
        """
        x = x_T.float()

        # 1. Text-conditioned normalization
        text_emb = self.text_embedding(x, prompt_embeds_flat)

        # 2. SVD branch: operates on raw noise
        svd_out = self.unet_svd(x)

        # 3. Transformer branch: operates on noise + text_emb
        emb_out = self.unet_embedding((x + text_emb).float())

        # 4. Combine: golden_noise = svd + scaled_text + beta * transformer
        golden_noise = (
            svd_out
            + (2 * torch.sigmoid(self._alpha) - 1) * text_emb
            + self._beta * emb_out
        )

        return golden_noise


# ──────────────────────────────────────────────────────────────────────────── #
# Pipeline loader  (same as generate_spatial_seeds.py)
# ──────────────────────────────────────────────────────────────────────────── #

def load_pipeline(cfg_pipeline: dict, cache_dir: str, device: torch.device):
    """Instantiate the requested diffusion pipeline."""
    pipeline_name = cfg_pipeline["pipeline_name"]
    model_id = cfg_pipeline.get("model_id", DEFAULT_MODEL_IDS[pipeline_name])

    dtype_str = cfg_pipeline.get("torch_dtype", "float16")
    torch_dtype = {"float16": torch.float16, "float32": torch.float32,
                   "bfloat16": torch.bfloat16}[dtype_str]

    scheduler_name = cfg_pipeline["scheduler_name"]
    model_cache = os.path.join(cache_dir, pipeline_name)
    os.makedirs(model_cache, exist_ok=True)

    SchedulerCls = SCHEDULER_MAP[scheduler_name]
    scheduler = SchedulerCls.from_pretrained(
        model_id, subfolder="scheduler", cache_dir=model_cache
    )

    PipeCls = PIPELINE_CLS[pipeline_name]
    extra = {}
    if pipeline_name == "sd":
        extra = {"safety_checker": None, "requires_safety_checker": False}

    pipe = PipeCls.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        scheduler=scheduler,
        cache_dir=model_cache,
        **extra,
    )
    pipe = pipe.to(device)
    return pipe


# ──────────────────────────────────────────────────────────────────────────── #
# Main
# ──────────────────────────────────────────────────────────────────────────── #

def main():
    # ------------------------------------------------------------------ #
    # CLI
    # ------------------------------------------------------------------ #
    parser = argparse.ArgumentParser(
        description="NPNet Inference — generate golden-noise images for every (prompt, seed) pair."
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Path to the YAML config file.")
    parser.add_argument("--prompt_start", type=int, default=None,
                        help="Override data.prompt_start from the YAML.")
    parser.add_argument("--prompt_end", type=int, default=None,
                        help="Override data.prompt_end from the YAML.")
    parser.add_argument("--seed_start", type=int, default=None,
                        help="Override seeds.seed_start.")
    parser.add_argument("--seed_end", type=int, default=None,
                        help="Override seeds.seed_end.")
    parser.add_argument("--prompt_ids_file", type=str, default=None,
                        help="JSON file with list of specific prompt indices.")
    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    # Load config
    # ------------------------------------------------------------------ #
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    cfg_data        = cfg["data"]
    cfg_seeds       = cfg["seeds"]
    cfg_pipeline    = cfg["pipeline"]
    cfg_checkpoints = cfg["checkpoints"]
    cfg_npnet       = cfg["npnet"]

    # Data params (CLI overrides YAML)
    csv_file        = cfg_data["csv_file"]
    prompt_start    = args.prompt_start if args.prompt_start is not None else cfg_data.get("prompt_start", 0)
    prompt_end      = args.prompt_end   if args.prompt_end   is not None else cfg_data.get("prompt_end", -1)
    negative_prompt = cfg_data.get("negative_prompt", "")

    # Seed params (CLI overrides YAML)
    seed_start = args.seed_start if args.seed_start is not None else cfg_seeds.get("seed_start", 0)
    seed_end   = args.seed_end   if args.seed_end   is not None else cfg_seeds.get("seed_end", 4)
    seed_mode  = cfg_seeds.get("type", cfg_seeds.get("mode", "sequential"))
    seed_count = cfg_seeds.get("seed_count", 10)

    # Exclusion range (optional)
    exclude_start = cfg_seeds.get("exclude_start", None)
    exclude_end   = cfg_seeds.get("exclude_end", None)

    # Pipeline params
    pipeline_name       = cfg_pipeline["pipeline_name"]
    guidance_method     = cfg_pipeline.get("guidance_method", "CFG")
    guidance_params     = cfg_pipeline.get("guidance_params", {"guidance_scale": 7.5})
    num_inference_steps = cfg_pipeline.get("num_inference_steps", 50)
    height              = cfg_pipeline.get("height", 256)
    width               = cfg_pipeline.get("width", 256)

    # Checkpoint params
    cache_dir       = cfg_checkpoints["cache_dir"]
    output_dir      = cfg_checkpoints["output_dir"]
    logs_dir        = cfg_checkpoints.get("logs_dir", os.path.join(output_dir, "logs"))
    flag_save_img   = cfg_checkpoints.get("flag_save_images", True)
    flag_save_lat   = cfg_checkpoints.get("flag_save_latents", True)
    flag_save_npz   = cfg_checkpoints.get("flag_save_npz", True)
    skip_existing   = cfg_checkpoints.get("skip_existing", True)

    # NPNet params
    npnet_checkpoint = cfg_npnet["checkpoint_path"]
    npnet_resolution = cfg_npnet.get("resolution", 128)  # default for SDXL: 1024//8 = 128

    # ------------------------------------------------------------------ #
    # Derived paths
    # ------------------------------------------------------------------ #
    experiment_name = cfg.get("experiment_name", f"{pipeline_name}_npnet_inference")
    images_dir  = os.path.join(output_dir, experiment_name, "images")
    latents_dir = os.path.join(output_dir, experiment_name, "latents")
    npz_dir     = os.path.join(output_dir, experiment_name, "npz")
    log_exp_dir = os.path.join(logs_dir, experiment_name)
    log_file    = os.path.join(log_exp_dir, f"{experiment_name}.log")

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(latents_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)
    os.makedirs(log_exp_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Load CSV
    # ------------------------------------------------------------------ #
    df = pd.read_csv(csv_file)
    assert "prompt" in df.columns, f"CSV must have a 'prompt' column. Found: {list(df.columns)}"

    if args.prompt_ids_file is not None:
        with open(args.prompt_ids_file, "r") as fids:
            prompt_indices = json.load(fids)
        df_slice = df.iloc[prompt_indices].reset_index(drop=True)
        prompt_start = prompt_indices[0]
        prompt_end = prompt_indices[-1] + 1
    else:
        if prompt_end == -1:
            prompt_end = len(df)
        df_slice = df.iloc[prompt_start:prompt_end].reset_index(drop=True)
    num_prompts = len(df_slice)

    # Seed pool (with optional exclusion range)
    if exclude_start is not None and exclude_end is not None:
        all_seeds_pool = [s for s in range(seed_start, seed_end + 1)
                          if s < exclude_start or s > exclude_end]
    else:
        all_seeds_pool = list(range(seed_start, seed_end + 1))

    def get_seeds_for_prompt(prompt_id: int) -> list:
        """Return seeds for a given prompt_id (sequential or per_prompt_random)."""
        if seed_mode == "per_prompt_random":
            rng = np.random.RandomState(seed=prompt_id + 100000)
            count = min(seed_count, len(all_seeds_pool))
            selected = rng.choice(all_seeds_pool, size=count, replace=False)
            return sorted(selected.tolist())
        else:
            return all_seeds_pool

    if seed_mode == "per_prompt_random":
        num_seeds = min(seed_count, len(all_seeds_pool))
    else:
        num_seeds = len(all_seeds_pool)
    total_generations = num_prompts * num_seeds

    exclude_info = ""
    if exclude_start is not None and exclude_end is not None:
        exclude_info = f"\n  Exclude Range   : [{exclude_start}, {exclude_end}]"

    # ------------------------------------------------------------------ #
    # Device
    # ------------------------------------------------------------------ #
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    # ------------------------------------------------------------------ #
    # Banner
    # ------------------------------------------------------------------ #
    banner = (
        "\n" + "=" * 72 +
        f"\n  NPNet Inference" +
        f"\n  Pipeline        : {pipeline_name}" +
        f"\n  Model ID        : {cfg_pipeline.get('model_id', DEFAULT_MODEL_IDS[pipeline_name])}" +
        f"\n  Scheduler       : {cfg_pipeline['scheduler_name']}" +
        f"\n  Inference Steps : {num_inference_steps}" +
        f"\n  Guidance        : {guidance_method}  {guidance_params}" +
        f"\n  NPNet Checkpoint: {npnet_checkpoint}" +
        f"\n  NPNet Resolution: {npnet_resolution}" +
        f"\n  CSV             : {csv_file}" +
        f"\n  Prompts         : [{prompt_start}, {prompt_end})  ({num_prompts} prompts)" +
        f"\n  Seed Type       : {seed_mode}" +
        f"\n  Seeds Range     : [{seed_start}, {seed_end}]  (pool size: {len(all_seeds_pool)})" +
        exclude_info +
        f"\n  Seeds per prompt: {num_seeds}" +
        f"\n  Total images    : {total_generations}" +
        f"\n  Images dir      : {images_dir}" +
        f"\n  Latents dir     : {latents_dir}" +
        f"\n  NPZ dir         : {npz_dir}" +
        f"\n  Log file        : {log_file}" +
        f"\n  Skip existing   : {skip_existing}" +
        f"\n  Device          : {device}" +
        "\n" + "=" * 72 + "\n"
    )
    print(banner)
    with open(log_file, "a") as f:
        f.write(banner)

    # ------------------------------------------------------------------ #
    # Load NPNet
    # ------------------------------------------------------------------ #
    print("Loading NPNet …")
    t0 = time.time()
    npnet = NPNet(npnet_checkpoint, resolution=npnet_resolution, device=device)
    print(f"NPNet loaded in {time.time() - t0:.1f}s\n")

    # ------------------------------------------------------------------ #
    # Load SDXL pipeline
    # ------------------------------------------------------------------ #
    print("Loading diffusion pipeline …")
    t0 = time.time()
    pipe = load_pipeline(cfg_pipeline, cache_dir, device)
    print(f"Pipeline loaded in {time.time() - t0:.1f}s\n")

    # Guidance kwargs
    if guidance_method == "NoGuidance":
        call_kwargs = {"guidance_scale": 1.0}
    else:
        call_kwargs = {"guidance_scale": 10.0}

    # ------------------------------------------------------------------ #
    # Generation loop
    # ------------------------------------------------------------------ #
    generated = 0
    skipped   = 0
    failed    = 0

    pbar = tqdm(total=total_generations, desc="NPNet Inference", unit="img")

    for row_idx, row in df_slice.iterrows():
        prompt_id = int(row["prompt_id"])
        prompt    = row["prompt"]

        prompt_seeds = get_seeds_for_prompt(prompt_id)

        # --------------------------------------------------------------- #
        # Encode prompt ONCE per prompt (shared across all seeds)
        # --------------------------------------------------------------- #
        with torch.no_grad():
            (
                prompt_embeds,
                negative_prompt_embeds,
                pooled_prompt_embeds,
                negative_pooled_prompt_embeds,
            ) = pipe.encode_prompt(prompt=prompt, device=device)

            # Flatten for NPNet: (1, seq_len, 2048) → (1, seq_len * 2048)
            prompt_embeds_flat = prompt_embeds.float().view(prompt_embeds.shape[0], -1)

        for seed in prompt_seeds:
            stem       = build_filename(prompt, prompt_id, seed)
            image_path = os.path.join(images_dir, f"{stem}.png")
            latent_path = os.path.join(latents_dir, f"{stem}.pt")
            npz_path   = os.path.join(npz_dir, f"{stem}.npz")

            # ----- skip existing ----- #
            if skip_existing:
                img_done = (not flag_save_img) or os.path.exists(image_path)
                lat_done = (not flag_save_lat) or os.path.exists(latent_path)
                npz_done = (not flag_save_npz) or os.path.exists(npz_path)
                if img_done and lat_done and npz_done:
                    skipped += 1
                    pbar.update(1)
                    continue

            # ----- generate ----- #
            t_start = time.time()
            try:
                # 1. Create x_T exactly as generate_spatial_seeds.py does
                generator = get_seed_generator(seed)

                latent_size = pipe.default_sample_size   # 128 for SDXL
                if hasattr(pipe, 'transformer'):
                    num_channels = pipe.transformer.config.in_channels
                    pipe_dtype = pipe.transformer.dtype
                else:
                    num_channels = pipe.unet.config.in_channels
                    pipe_dtype = pipe.unet.dtype

                x_T = torch.randn(
                    (1, num_channels, latent_size, latent_size),
                    generator=generator,
                    dtype=pipe_dtype,
                    device="cpu",
                )

                # 2. Run NPNet to produce golden noise
                with torch.no_grad():
                    golden_noise = npnet.forward(
                        x_T.to(device),
                        prompt_embeds_flat,
                    )

                # 3. Save NPZ: original x_T and golden_noise
                if flag_save_npz:
                    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
                    np.savez(
                        npz_path,
                        x_T=x_T.cpu().numpy(),
                        golden_noise=golden_noise.cpu().numpy(),
                    )

                # 4. Save golden_noise latent as .pt
                if flag_save_lat:
                    os.makedirs(os.path.dirname(latent_path), exist_ok=True)
                    torch.save(golden_noise.cpu(), latent_path)

                # 5. Run SDXL denoising with golden_noise as initial latent
                golden_noise_half = golden_noise.to(pipe_dtype)

                with torch.no_grad():
                    (
                        images,
                        _intermediate_images,
                        intermediate_latents,
                    ) = pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        num_inference_steps=num_inference_steps,
                        guidance_method=guidance_method,
                        guidance_params=guidance_params,
                        return_dict=False,
                        generator=generator,
                        latents=golden_noise_half.to(device),
                        output_type="pil",
                        return_intermediates=False,
                        **call_kwargs,
                    )

                    del intermediate_latents, _intermediate_images
                    torch.cuda.empty_cache()

                # 6. Save image
                if flag_save_img:
                    pil_img = images[0]
                    if height is not None and width is not None:
                        if (pil_img.width, pil_img.height) != (width, height):
                            pil_img = pil_img.resize((width, height), Image.LANCZOS)
                    os.makedirs(os.path.dirname(image_path), exist_ok=True)
                    pil_img.save(image_path)
                del images

                elapsed = time.time() - t_start

                write_log_entry(
                    log_file,
                    prompt_idx=prompt_id,
                    seed=seed,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image_path=image_path,
                    latent_path=latent_path,
                    status="SUCCESS",
                    elapsed_sec=elapsed,
                    extra={
                        "Guidance Method": guidance_method,
                        "Guidance Params": str(guidance_params),
                        "Inference Steps": num_inference_steps,
                        "NPNet Checkpoint": npnet_checkpoint,
                        "NPZ Path": npz_path,
                    },
                )
                generated += 1

            except Exception as exc:
                elapsed = time.time() - t_start
                write_log_entry(
                    log_file,
                    prompt_idx=prompt_id,
                    seed=seed,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image_path=image_path,
                    latent_path=latent_path,
                    status=f"FAILED — {exc}",
                    elapsed_sec=elapsed,
                )
                failed += 1
                import traceback
                print(f"\n[ERROR] prompt_id={prompt_id} seed={seed}: {exc}")
                traceback.print_exc()

            # ----- cleanup ----- #
            torch.cuda.empty_cache()
            gc.collect()
            pbar.update(1)

    pbar.close()

    # ------------------------------------------------------------------ #
    # Final summary
    # ------------------------------------------------------------------ #
    summary = (
        "\n" + "=" * 72 +
        f"\n  DONE — NPNet Inference" +
        f"\n  Generated : {generated}" +
        f"\n  Skipped   : {skipped}" +
        f"\n  Failed    : {failed}" +
        f"\n  Total     : {total_generations}" +
        "\n" + "=" * 72 + "\n"
    )
    print(summary)
    with open(log_file, "a") as f:
        f.write(summary)


# ──────────────────────────────────────────────────────────────────────────── #
if __name__ == "__main__":
    main()
