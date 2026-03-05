#!/usr/bin/env python3
"""
Reliable Image Generation — Inference Script

For each test prompt, extract the spatial relation from the prompt text,
look up the top-performing seeds for that relation from reliable_seeds.json,
pick one seed at random from the top-K, create the initial latent x_T using
that seed (identical to generate_spatial_seeds.py), run the SDXL pipeline,
and save both the image and the latent.
"""

# ──────────────────────────────────────────────────────────────────────────── #
# Imports
# ──────────────────────────────────────────────────────────────────────────── #

import os
import sys
import gc
import argparse
import json
import time
import datetime
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Repo root on sys.path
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
# Helpers  (mirrored from generate_spatial_seeds.py)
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

# All spatial relations we recognise (longest first for greedy matching)
KNOWN_RELATIONS = sorted([
    "on the left of",
    "on the right of",
    "on top of",
    "on the top of",
    "under",
    "in front of",
    "behind",
    "next to",
    "above",
], key=len, reverse=True)

# Map variant phrasings in test prompts to canonical keys in reliable_seeds.json
RELATION_ALIAS = {
    "on the top of": "on top of",
}


def extract_relation(prompt: str) -> str:
    """Extract the spatial relation phrase from a prompt string."""
    prompt_lower = prompt.lower()
    for rel in KNOWN_RELATIONS:
        if rel in prompt_lower:
            return rel
    raise ValueError(f"No known spatial relation found in prompt: {prompt!r}")


def get_seed_generator(seed: int, device: str = "cpu") -> torch.Generator:
    """Return a seeded torch Generator."""
    return torch.Generator(device=device).manual_seed(seed)


def _sanitize_prompt(prompt: str, max_len: int = 60) -> str:
    """Turn a prompt into a filesystem-safe slug."""
    import re
    slug = prompt.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug[:max_len].rstrip("_")


def build_filename(prompt: str, prompt_id: int, seed: int) -> str:
    """Canonical filename stem: {prompt_slug}_{promptid}_{seed}."""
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
    """Append one structured log entry."""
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
    """Save the final-step latent as a .pt file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(latent_tensor.cpu(), save_path)


def save_image(pil_image: Image.Image, save_path: str):
    """Save a PIL image to disk."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pil_image.save(save_path)


# ──────────────────────────────────────────────────────────────────────────── #
# Pipeline loader  (same as generate_spatial_seeds.py)
# ──────────────────────────────────────────────────────────────────────────── #

def load_pipeline(cfg_pipeline: dict, cache_dir: str, device: torch.device):
    """Instantiate the requested pipeline, downloading weights if needed."""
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
        description="Reliable Image Generation — pick per-relation top seeds "
                    "from reliable_seeds.json and generate images + latents."
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Path to the YAML config file.")
    parser.add_argument("--prompt_start", type=int, default=None,
                        help="Override data.prompt_start from the YAML.")
    parser.add_argument("--prompt_end", type=int, default=None,
                        help="Override data.prompt_end from the YAML.")
    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    # Load config
    # ------------------------------------------------------------------ #
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    cfg_data        = cfg["data"]
    cfg_pipeline    = cfg["pipeline"]
    cfg_checkpoints = cfg["checkpoints"]
    cfg_seeds       = cfg["seeds"]

    # Data params
    csv_file        = cfg_data["csv_file"]
    negative_prompt = cfg_data.get("negative_prompt", "")
    prompt_start    = args.prompt_start if args.prompt_start is not None else cfg_data.get("prompt_start", 0)
    prompt_end      = args.prompt_end   if args.prompt_end   is not None else cfg_data.get("prompt_end", -1)

    # Reliable seeds params
    reliable_seeds_path = cfg_seeds["reliable_seeds_json"]
    top_k               = cfg_seeds.get("top_k", 3)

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
    experiment_name = cfg.get("experiment_name", f"{pipeline_name}_reliable_seeds")
    images_dir  = os.path.join(output_dir, experiment_name, "images")
    latents_dir = os.path.join(output_dir, experiment_name, "latents")
    log_exp_dir = os.path.join(logs_dir, experiment_name)
    log_file    = os.path.join(log_exp_dir, f"{experiment_name}.log")

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(latents_dir, exist_ok=True)
    os.makedirs(log_exp_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Load reliable seeds JSON
    # ------------------------------------------------------------------ #
    with open(reliable_seeds_path, "r") as f:
        reliable_seeds = json.load(f)

    # Build lookup: relation_phrase -> list of top-K seeds
    relation_top_seeds = {}
    for key, value in reliable_seeds.items():
        if key.startswith("_"):
            continue  # skip _metadata, _overall
        top_seeds = value.get(f"top_{top_k}_seeds", value.get("top_3_seeds"))
        relation_top_seeds[key] = top_seeds

    print(f"\nReliable seeds (top {top_k}) per relation:")
    for rel, seeds in relation_top_seeds.items():
        print(f"  {rel:>20s} → {seeds}")
    print()

    # ------------------------------------------------------------------ #
    # Load CSV
    # ------------------------------------------------------------------ #
    df = pd.read_csv(csv_file)
    assert "prompt" in df.columns, f"CSV must have a 'prompt' column. Found: {list(df.columns)}"

    if prompt_end == -1:
        prompt_end = len(df)
    df_slice = df.iloc[prompt_start:prompt_end].reset_index(drop=True)
    num_prompts = len(df_slice)

    # ------------------------------------------------------------------ #
    # Banner
    # ------------------------------------------------------------------ #
    banner = (
        "\n" + "=" * 72 +
        f"\n  Reliable Image Generation" +
        f"\n  Pipeline        : {pipeline_name}" +
        f"\n  Model ID        : {cfg_pipeline.get('model_id', DEFAULT_MODEL_IDS[pipeline_name])}" +
        f"\n  Scheduler       : {cfg_pipeline['scheduler_name']}" +
        f"\n  Inference Steps : {num_inference_steps}" +
        f"\n  Guidance        : {guidance_method}  {guidance_params}" +
        f"\n  CSV             : {csv_file}" +
        f"\n  Prompts         : [{prompt_start}, {prompt_end})  ({num_prompts} prompts)" +
        f"\n  Reliable Seeds  : {reliable_seeds_path}" +
        f"\n  Top-K           : {top_k}" +
        f"\n  Total images    : {num_prompts}  (1 per prompt)" +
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
    # Load pipeline
    # ------------------------------------------------------------------ #
    print("Loading pipeline …")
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

    pbar = tqdm(total=num_prompts, desc="Generating", unit="img")

    for row_idx, row in df_slice.iterrows():
        prompt_id = int(row["prompt_id"])
        prompt    = row["prompt"]

        # ---- Extract relation from prompt text ---- #
        raw_relation = extract_relation(prompt)
        # Map alias to canonical key (e.g. "on the top of" -> "on top of")
        canonical_relation = RELATION_ALIAS.get(raw_relation, raw_relation)

        if canonical_relation not in relation_top_seeds:
            print(f"\n[WARNING] Relation '{canonical_relation}' (from '{raw_relation}') "
                  f"not found in reliable_seeds.json. Skipping prompt_id={prompt_id}.")
            skipped += 1
            pbar.update(1)
            continue

        top_seeds = relation_top_seeds[canonical_relation]

        # ---- Pick one seed at random from top-K ---- #
        # Use prompt_id as random state for reproducibility
        rng = np.random.RandomState(seed=prompt_id + 200000)
        seed = int(rng.choice(top_seeds))

        stem        = build_filename(prompt, prompt_id, seed)
        image_path  = os.path.join(images_dir, f"{stem}.png")
        latent_path = os.path.join(latents_dir, f"{stem}.pt")

        # ---- Skip existing ---- #
        if skip_existing:
            img_done = (not flag_save_img) or os.path.exists(image_path)
            lat_done = (not flag_save_lat) or os.path.exists(latent_path)
            if img_done and lat_done:
                skipped += 1
                pbar.update(1)
                continue

        # ---- Generate ---- #
        t_start = time.time()
        try:
            generator = get_seed_generator(seed)

            # Create x_T at native latent resolution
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

            # Save x_T (the initial noise latent)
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

            # Save image
            if flag_save_img:
                pil_img = images[0]
                if height is not None and width is not None:
                    if (pil_img.width, pil_img.height) != (width, height):
                        pil_img = pil_img.resize((width, height), Image.LANCZOS)
                save_image(pil_img, image_path)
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
                    "Relation (raw)": raw_relation,
                    "Relation (key)": canonical_relation,
                    "Top-K Seeds": str(top_seeds),
                    "Selected Seed": seed,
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

        # Cleanup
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
        f"\n  Total     : {num_prompts}" +
        "\n" + "=" * 72 + "\n"
    )
    print(summary)
    with open(log_file, "a") as f:
        f.write(summary)


# ──────────────────────────────────────────────────────────────────────────── #
if __name__ == "__main__":
    main()
