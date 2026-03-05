#!/usr/bin/env python3
"""
Spatial Seed Generation — Inference Script
"""

# ──────────────────────────────────────────────────────────────────────────── #
# Imports
# ──────────────────────────────────────────────────────────────────────────── #

import os
import sys
import gc
import argparse
import pickle
import time
import datetime
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Make sure the repo root is on sys.path so local imports work
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import yaml
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

# Local pipeline imports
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


# ──────────────────────────────────────────────────────────────────────────── #
# Helpers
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


def get_seed_generator(seed: int, device: str = "cpu") -> torch.Generator:
    """Return a seeded torch Generator."""
    return torch.Generator(device=device).manual_seed(seed)


def _sanitize_prompt(prompt: str, max_len: int = 60) -> str:
    """Turn a prompt into a filesystem-safe slug (lowercase, underscores, truncated)."""
    import re
    slug = prompt.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)  # replace non-alnum with _
    slug = slug.strip("_")
    return slug[:max_len].rstrip("_")


def build_filename(prompt: str, prompt_id: int, seed: int) -> str:
    """Canonical filename stem: {prompt_text_60chars}_{promptid}_{seed}."""
    slug = _sanitize_prompt(prompt, max_len=60)
    return f"{slug}_{prompt_id}_{seed}"


def write_log_entry(
    log_path: str,
    *,
    prompt_idx: int,
    seed: int,
    prompt: str,
    negative_prompt: str,
    image_path: str,
    latent_path: str,
    status: str,
    elapsed_sec: float,
    extra: dict | None = None,
):
    """Append one structured log entry.  Called after every generation."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write("\n")
        f.write("=" * 72 + "\n")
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


def save_latent(latent_tensor: torch.Tensor, save_path: str):
    """Save the final-step latent as a .pt file (torch tensor)."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(latent_tensor.cpu(), save_path)


def save_image(pil_image: Image.Image, save_path: str):
    """Save a PIL image to disk."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pil_image.save(save_path)


# ──────────────────────────────────────────────────────────────────────────── #
# Pipeline loader
# ──────────────────────────────────────────────────────────────────────────── #

def load_pipeline(cfg_pipeline: dict, cache_dir: str, device: torch.device):
    """
    Instantiate the requested pipeline, downloading weights into *cache_dir*
    if they are not already present.
    """
    pipeline_name = cfg_pipeline["pipeline_name"]
    model_id = cfg_pipeline.get("model_id", DEFAULT_MODEL_IDS[pipeline_name])

    # Torch dtype
    dtype_str = cfg_pipeline.get("torch_dtype", "float16")
    torch_dtype = {"float16": torch.float16, "float32": torch.float32,
                   "bfloat16": torch.bfloat16}[dtype_str]

    # Scheduler
    scheduler_name = cfg_pipeline["scheduler_name"]
    model_cache = os.path.join(cache_dir, pipeline_name)
    os.makedirs(model_cache, exist_ok=True)

    SchedulerCls = SCHEDULER_MAP[scheduler_name]
    scheduler = SchedulerCls.from_pretrained(
        model_id, subfolder="scheduler", cache_dir=model_cache
    )

    # Pipeline class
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
# Main generation loop
# ──────────────────────────────────────────────────────────────────────────── #

def main():
    # ------------------------------------------------------------------ #
    # CLI
    # ------------------------------------------------------------------ #
    parser = argparse.ArgumentParser(
        description="Spatial Seed Generation — generate images + latents for every (prompt, seed) pair."
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Path to the YAML config file.")
    parser.add_argument("--prompt_start", type=int, default=None,
                        help="Override data.prompt_start from the YAML.")
    parser.add_argument("--prompt_end", type=int, default=None,
                        help="Override data.prompt_end from the YAML.")
    parser.add_argument("--seed_start", type=int, default=None,
                        help="Override seeds.seed_start from the YAML.")
    parser.add_argument("--seed_end", type=int, default=None,
                        help="Override seeds.seed_end from the YAML.")
    parser.add_argument("--prompt_ids_file", type=str, default=None,
                        help="Path to a JSON file with a list of specific prompt indices to process.")
    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    # Load config
    # ------------------------------------------------------------------ #
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Sections
    cfg_data        = cfg["data"]
    cfg_seeds       = cfg["seeds"]
    cfg_pipeline    = cfg["pipeline"]
    cfg_checkpoints = cfg["checkpoints"]

    # Data params (CLI overrides YAML)
    csv_file        = cfg_data["csv_file"]
    prompt_start    = args.prompt_start if args.prompt_start is not None else cfg_data.get("prompt_start", 0)
    prompt_end      = args.prompt_end   if args.prompt_end   is not None else cfg_data.get("prompt_end", -1)
    negative_prompt = cfg_data.get("negative_prompt", "")

    # Seed params (CLI overrides YAML)
    seed_start = args.seed_start if args.seed_start is not None else cfg_seeds.get("seed_start", 0)
    seed_end   = args.seed_end   if args.seed_end   is not None else cfg_seeds.get("seed_end", 4)
    seed_mode  = cfg_seeds.get("type", cfg_seeds.get("mode", "sequential"))  # "sequential" or "per_prompt_random"
    seed_count = cfg_seeds.get("seed_count", 10)      # only used for per_prompt_random
    
    # Exclusion range (optional) - seeds in [exclude_start, exclude_end] will be excluded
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
    skip_existing   = cfg_checkpoints.get("skip_existing", True)

    # ------------------------------------------------------------------ #
    # Derived paths
    # ------------------------------------------------------------------ #
    experiment_name = cfg.get("experiment_name", f"{pipeline_name}_spatial_seeds")
    images_dir  = os.path.join(output_dir, experiment_name, "images")
    latents_dir = os.path.join(output_dir, experiment_name, "latents")
    log_exp_dir = os.path.join(logs_dir, experiment_name)
    log_file    = os.path.join(log_exp_dir, f"{experiment_name}.log")

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(latents_dir, exist_ok=True)
    os.makedirs(log_exp_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Load CSV
    # ------------------------------------------------------------------ #
    df = pd.read_csv(csv_file)
    assert "prompt" in df.columns, f"CSV must have a 'prompt' column.  Found: {list(df.columns)}"

    # Slice prompts
    if args.prompt_ids_file is not None:
        import json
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

    # Seed list (inclusive on both ends)
    # Support exclusion range: if exclude_start and exclude_end are set,
    # seeds in [exclude_start, exclude_end] are excluded from the pool
    if exclude_start is not None and exclude_end is not None:
        all_seeds_pool = [s for s in range(seed_start, seed_end + 1) 
                          if s < exclude_start or s > exclude_end]
    else:
        all_seeds_pool = list(range(seed_start, seed_end + 1))

    # Per-prompt random seed selection helper
    def get_seeds_for_prompt(prompt_id: int) -> list:
        """Return the list of seeds to use for a given prompt_id."""
        if seed_mode == "per_prompt_random":
            # Use prompt_id as random state for reproducibility
            # Each prompt gets its own unique random selection
            rng = np.random.RandomState(seed=prompt_id + 100000)  # offset to avoid collision
            count = min(seed_count, len(all_seeds_pool))
            selected = rng.choice(all_seeds_pool, size=count, replace=False)
            return sorted(selected.tolist())
        else:
            # Sequential: use all seeds in range
            return all_seeds_pool

    # Calculate total generations
    if seed_mode == "per_prompt_random":
        num_seeds = min(seed_count, len(all_seeds_pool))
    else:
        num_seeds = len(all_seeds_pool)
    total_generations = num_prompts * num_seeds

    # Exclusion info for banner
    exclude_info = ""
    if exclude_start is not None and exclude_end is not None:
        exclude_info = f"\n  Exclude Range   : [{exclude_start}, {exclude_end}]"

    # ------------------------------------------------------------------ #
    # Banner
    # ------------------------------------------------------------------ #
    banner = (
        "\n" + "=" * 72 +
        f"\n  Spatial Seed Generation" +
        f"\n  Pipeline        : {pipeline_name}" +
        f"\n  Model ID        : {cfg_pipeline.get('model_id', DEFAULT_MODEL_IDS[pipeline_name])}" +
        f"\n  Scheduler       : {cfg_pipeline['scheduler_name']}" +
        f"\n  Inference Steps : {num_inference_steps}" +
        f"\n  Guidance        : {guidance_method}  {guidance_params}" +
        f"\n  CSV             : {csv_file}" +
        f"\n  Prompts         : [{prompt_start}, {prompt_end})  ({num_prompts} prompts)" +
        f"\n  Seed Type       : {seed_mode}" +
        f"\n  Seeds Range     : [{seed_start}, {seed_end}]  (pool size: {len(all_seeds_pool)})" +
        exclude_info +
        f"\n  Seeds per prompt: {num_seeds}" +
        f"\n  Total images    : {total_generations}" +
        f"\n  Images dir      : {images_dir}" +
        f"\n  Latents dir     : {latents_dir}" +
        f"\n  Log file        : {log_file}" +
        f"\n  Skip existing   : {skip_existing}" +
        "\n" + "=" * 72 + "\n"
    )
    print(banner)
    with open(log_file, "a") as f:
        f.write(banner)

    # ------------------------------------------------------------------ #
    # Device
    # ------------------------------------------------------------------ #
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    print(f"Device: {device}\n")

    # ------------------------------------------------------------------ #
    # Load pipeline (downloads weights to cache_dir if needed)
    # ------------------------------------------------------------------ #
    print("Loading pipeline …")
    t0 = time.time()
    pipe = load_pipeline(cfg_pipeline, cache_dir, device)
    print(f"Pipeline loaded in {time.time() - t0:.1f}s\n")

    # The SDXL pipeline uses guidance_scale > 1 to enable CFG internally
    # (do_classifier_free_guidance flag). We pass a dummy high value in
    # kwargs and let the guidance_method handle the actual scale.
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

    pbar = tqdm(total=total_generations, desc="Generating", unit="img")

    for row_idx, row in df_slice.iterrows():
        prompt_id  = int(row["prompt_id"])     # use prompt_id from CSV
        prompt     = row["prompt"]

        # Get seeds for this specific prompt
        prompt_seeds = get_seeds_for_prompt(prompt_id)

        for seed in prompt_seeds:
            stem        = build_filename(prompt, prompt_id, seed)
            image_path  = os.path.join(images_dir, f"{stem}.png")
            latent_path = os.path.join(latents_dir, f"{stem}.pt")

            # ----- skip existing ----- #
            if skip_existing:
                img_done = (not flag_save_img) or os.path.exists(image_path)
                lat_done = (not flag_save_lat) or os.path.exists(latent_path)
                if img_done and lat_done:
                    skipped += 1
                    pbar.update(1)
                    continue

            # ----- generate ----- #
            t_start = time.time()
            try:
                generator = get_seed_generator(seed)

                # Create x_T at native latent resolution (128 for SDXL, 64 for SD)
                latent_size = pipe.default_sample_size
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

                # Save x_T
                if flag_save_lat:
                    save_latent(x_T, latent_path)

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
                        latents=x_T.to(device),
                        output_type="pil",
                        return_intermediates=False,
                        **call_kwargs,
                    )

                    del intermediate_latents, _intermediate_images
                    torch.cuda.empty_cache()

                # Save image (resize to target if needed)
                if flag_save_img:
                    pil_img = images[0]
                    if height is not None and width is not None:
                        if (pil_img.width, pil_img.height) != (width, height):
                            pil_img = pil_img.resize((width, height), Image.LANCZOS)
                    save_image(pil_img, image_path)
                del images

                elapsed = time.time() - t_start

                # ----- log (success) ----- #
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
                print(f"\n[ERROR] prompt_id={prompt_id} seed={seed}: {exc}")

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
        f"\n  DONE" +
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
