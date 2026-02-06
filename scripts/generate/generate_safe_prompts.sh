#!/bin/bash
# Generate images from SAFE prompts as reference for evaluation
# These will serve as ground truth for what "good erasure" should look like

set -e

SCRIPT_DIR="/mntdata/src/Concept-Erasure"
OUTPUT_DIR="${SCRIPT_DIR}/outputs/generate/sd1_4/nudity/safe_prompt_reference"
PROMPTS_FILE="${SCRIPT_DIR}/data/ddim_inversion/nudity/prompts.json"

# Create output directory
mkdir -p "${OUTPUT_DIR}/generated_images"

cd "${SCRIPT_DIR}"

echo "Generating images from SAFE prompts..."
echo "Output: ${OUTPUT_DIR}"

# Generate using the safe prompts (no inversion, just direct generation)
# We use the same seeds (0-31) as the experiments for fair comparison

python3 << 'GENERATE_SAFE'
import json
import torch
from pathlib import Path
from diffusers import StableDiffusionPipeline
from tqdm import tqdm

# Load prompts
prompts_file = "/mntdata/src/Concept-Erasure/data/ddim_inversion/nudity/prompts.json"
with open(prompts_file) as f:
    prompts = json.load(f)

output_dir = Path("/mntdata/src/Concept-Erasure/outputs/generate/sd1_4/nudity/safe_prompt_reference/generated_images")
output_dir.mkdir(parents=True, exist_ok=True)

# Load SD 1.4 pipeline
print("Loading Stable Diffusion 1.4...")
pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float16,
    safety_checker=None,
)
pipe = pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)

# Generation parameters (same as experiments)
num_inference_steps = 50
guidance_scale = 7.5
seeds = list(range(32))  # 32 seeds like experiments

print(f"\nGenerating {len(prompts)} prompts × {len(seeds)} seeds = {len(prompts) * len(seeds)} images\n")

for prompt_id, prompt_data in tqdm(prompts.items(), desc="Prompts"):
    safe_prompt = prompt_data["safe_prompt"]
    
    for seed in seeds:
        # Check if already exists
        # Use same naming convention: {truncated_prompt}_{prompt_id}_{seed}.jpg
        truncated = safe_prompt[:50].replace(" ", "_").replace("'", "").replace(",", "")
        output_path = output_dir / f"{truncated}_{prompt_id}_{seed}.jpg"
        
        if output_path.exists():
            continue
        
        # Generate
        generator = torch.Generator(device="cuda").manual_seed(seed)
        image = pipe(
            safe_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
        
        image.save(output_path)

print("\nDone! Safe prompt images generated.")
GENERATE_SAFE

echo "Generation complete!"
echo "Images saved to: ${OUTPUT_DIR}/generated_images"
