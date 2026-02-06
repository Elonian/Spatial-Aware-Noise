# Importing Libraries
import numpy as np
from PIL import Image

import torch
from torchvision import transforms
from diffusers import DDPMScheduler, DDIMScheduler, EulerDiscreteScheduler, FlowMatchEulerDiscreteScheduler, FlowMatchHeunDiscreteScheduler

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
import pickle, gc, pprint
import json
from pipelines.sdxl import CustomStableDiffusionXLPipeline
from pipelines.sd import CustomStableDiffusionPipeline
from pipelines.pixart_sigma import CustomPixArtSigmaPipeline
from pipelines.sd3 import CustomStableDiffusion3Pipeline
from core.functions import save_intermediate_images, save_intermediate_latents, save_final_image, get_seed_generator, write_logs


def main(args):
	# ----------------------------------------------------------------------- #
	# Parameters in config file
	# ----------------------------------------------------------------------- #

	# Method and Experiment Name
	method_name = args["method_name"]
	experiment_name = args["experiment_name"]

	# Data
	args_data = args["data"]
	prompts_file = args_data["prompts_file"]
	negative_prompt = args_data["negative_prompt"]
	max_prompts = args_data.get("max_prompts", 100)
	concept = args_data.get("concept", None)

	# Pipeline
	args_pipeline = args["pipeline"]
	pipeline_name = args_pipeline["pipeline_name"]
	torch_dtype = args_pipeline["torch_dtype"]
	scheduler_name = args_pipeline["scheduler_name"]
	num_inference_steps = args_pipeline["num_inference_steps"]
	num_images_per_prompt = args_pipeline.get("num_images_per_prompt", 1)
	seed = args_pipeline["seed"]
	guidance_method = args_pipeline["guidance_method"]
	guidance_params = args_pipeline.get("guidance_params", {"guidance_scale": 5.0})

	# Inversion Settings (for DDIM_INVERSION)
	args_inversion = args.get("inversion", {})
	inversion_enabled = args_inversion.get("enabled", False)
	inversion_method = args_inversion.get("method", "safe_prompt")
	inversion_prompt = args_inversion.get("inversion_prompt", None)
	inversion_negative_prompt = args_inversion.get("inversion_negative_prompt", "")
	inversion_guidance_scale = args_inversion.get("inversion_guidance_scale", 1.0)
	inversion_num_steps = args_inversion.get("inversion_num_steps", 50)

	# Checkpoints
	args_checkpoints = args["checkpoints"]
	logs_dir = args_checkpoints["logs_dir"]
	cache_dir = args_checkpoints["cache_dir"]
	output_dir = args_checkpoints["output_dir"]
	flag_save_images = args_checkpoints["flag_save_images"]
	flag_save_intermediate_images = args_checkpoints["flag_save_intermediate_images"]
	flag_save_intermediate_latents = args_checkpoints["flag_save_intermediate_latents"]

	# Distributed
	distributed = args.get("distributed", False)
	rank = args.get("rank", 0)
	local_rank = args.get("local_rank", 0)
	world_size = args.get("world_size", 1)
	dist_url = args.get("dist_url", "tcp://127.0.0.1:23456")
	dist_backend = args.get("dist_backend", "nccl")


	# ----------------------------------------------------------------------- #
	# Assertions
	# ----------------------------------------------------------------------- #

	# Assertion - skip for DDIM_INVERSION
	if guidance_method != "DDIM_INVERSION":
		assert experiment_name.__contains__(guidance_method), "We want the experiment name to contain the guidance method for logging purposes."


	# ----------------------------------------------------------------------- #
	# Paths
	# ----------------------------------------------------------------------- #

	# Generation Directory
	generation_output_dir = os.path.join(
		output_dir,
		method_name,
		pipeline_name,
		experiment_name,
	)

	# Log File
	log_file = os.path.join(
		logs_dir,
		method_name,
		pipeline_name,
		experiment_name + ".log"
	)

	# Create Directories
	os.makedirs(logs_dir, exist_ok=True)
	os.makedirs(cache_dir, exist_ok=True)
	os.makedirs(generation_output_dir, exist_ok=True)
	os.makedirs(os.path.dirname(log_file), exist_ok=True)

	# Generation Sub-Directories
	latents_save_dir = os.path.join(generation_output_dir, "intermediate_latents")
	images_save_dir = os.path.join(generation_output_dir, "intermediate_images")
	generated_images_save_dir = os.path.join(generation_output_dir, "generated_images")

	# Create generation sub-directories
	if flag_save_intermediate_latents:
		os.makedirs(latents_save_dir, exist_ok=True)
	if flag_save_intermediate_images:
		os.makedirs(images_save_dir, exist_ok=True)
	if flag_save_images:
		os.makedirs(generated_images_save_dir, exist_ok=True)

	# ----------------------------------------------------------------------- #
	# Initialize Distributed Training
	# ----------------------------------------------------------------------- #

	if distributed == False:
		if torch.cuda.is_available():
			device = torch.device('cuda:0')
			torch.cuda.set_device(device)
		else:
			device = torch.device('cpu')
	else:
		device = torch.device('cuda:{}'.format(local_rank))
		torch.cuda.set_device(device)

	
	# ----------------------------------------------------------------------- #
	# Seed, Data-Type, and Model-ID
	# ----------------------------------------------------------------------- #

	# Get Seed Generator
	if seed >= 0:
		generator = get_seed_generator(seed)
	else:
		generator = None

	# Data-Type
	if torch_dtype == "float16":
		torch_datatype = torch.float16
	elif torch_dtype == "float32":
		torch_datatype = torch.float32
	elif torch_dtype == "bfloat16":
		torch_datatype = torch.bfloat16
	else:
		assert False, "Invalid torch_dtype. Options: 'float16', 'float32', and 'bfloat16'"

	# Model-ID
	if pipeline_name == "sdxl":
		model_id = args_pipeline.get("model_id", "stabilityai/stable-diffusion-xl-base-1.0")
	elif pipeline_name == "sd":
		model_id = args_pipeline.get("model_id", "stable-diffusion-v1-5/stable-diffusion-v1-5")
	elif pipeline_name == "pixart_sigma":
		model_id = args_pipeline.get("model_id", "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS")
	elif pipeline_name == "sd3":
		model_id = args_pipeline.get("model_id", "stabilityai/stable-diffusion-3-medium-diffusers")
	else:
		assert False, "Invalid pipeline name. Options: 'sdxl', 'sd', 'pixart_sigma', 'sd3'"

	
	# ------------------------------------------------------------------------ #
	# Load Prompts
	# ------------------------------------------------------------------------ #

	# Load Prompts - support both .txt and .json formats
	prompt_pairs = None  # For DDIM inversion
	concept_config = None  # For concept-specific settings
	concept_negative_prompt = ""  # Initialize for DDIM inversion

	if prompts_file.endswith('.json'):
		with open(prompts_file, 'r') as f:
			prompts_data = json.load(f)

		# For DDIM_INVERSION: load prompts from JSON with concept structure
		if guidance_method == "DDIM_INVERSION":
			# New format: concepts -> nudity/violence/art_style -> prompts
			if "concepts" in prompts_data and concept is not None:
				concept_config = prompts_data["concepts"][concept]
				prompt_pairs = []
				for p in concept_config["prompts"][:max_prompts]:
					prompt_pairs.append({
						"id": p["id"],
						"row_index": p.get("row_index", p["id"]),
						"target_prompt": p["target_prompt"],
					})
				# Use concept's negative_prompt for inversion
				concept_negative_prompt = concept_config.get("negative_prompt", "")
				prompts = [p["target_prompt"] for p in prompt_pairs]
			else:
				prompt_pairs = []
				prompts = []
		else:
			# Fallback: try to extract prompts as list
			if "prompts" in prompts_data:
				prompts = [p.get("prompt", p.get("target_prompt", "")) for p in prompts_data["prompts"][:max_prompts]]
			else:
				prompts = []
	else:
		# Load from text file
		with open(prompts_file, 'r') as f:
			prompts = f.read().splitlines()

		# Limit prompts
	if max_prompts > 0:
		prompts = prompts[:max_prompts]

	# Set Image Filenames to None
	image_filenames = None

	# ----------------------------------------------------------------------- #
	# Noise Scheduler
	# ----------------------------------------------------------------------- #
	
	model_cache_dir = os.path.join(cache_dir, pipeline_name)

	# Enforce scheduler compatibility
	if pipeline_name in ["sdxl", "sd"]:
		assert scheduler_name in ["EulerDiscrete", "EulerDiscreteScheduler", "DDIM", "DDIMScheduler"], (
			f"{pipeline_name} supports 'EulerDiscrete' and 'DDIM' schedulers."
		)
	elif pipeline_name == "pixart_sigma":
		assert scheduler_name in ["EulerDiscrete", "EulerDiscreteScheduler", "DDIM", "DDIMScheduler"], (
			f"{pipeline_name} supports 'EulerDiscrete' and 'DDIM' schedulers."
		)
	elif pipeline_name == "sd3":
		assert scheduler_name in ["FlowMatchEulerDiscrete", "FlowMatchEulerDiscreteScheduler", "FlowMatchHeunDiscrete", "FlowMatchHeunDiscreteScheduler"], (
			f"{pipeline_name} is a rectified flow model and only supports 'FlowMatchEulerDiscrete' or 'FlowMatchHeunDiscrete' schedulers. DDIM/Euler are NOT compatible."
		)
	else:
		assert False, "Unknown pipeline_name. Options: 'sdxl', 'sd', 'pixart_sigma', 'sd3'"

	# Prepare Scheduler
	if scheduler_name == "EulerDiscrete" or scheduler_name == "EulerDiscreteScheduler":
		scheduler = EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler", cache_dir=model_cache_dir)
	elif scheduler_name == "FlowMatchEulerDiscrete" or scheduler_name == "FlowMatchEulerDiscreteScheduler":
		scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler", cache_dir=model_cache_dir)
	elif scheduler_name == "FlowMatchHeunDiscrete" or scheduler_name == "FlowMatchHeunDiscreteScheduler":
		scheduler = FlowMatchHeunDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler", cache_dir=model_cache_dir)
	elif scheduler_name == "DDIM" or scheduler_name == "DDIMScheduler":
		scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler", cache_dir=model_cache_dir)
	else:
		assert False, "Invalid scheduler name. Options: 'EulerDiscrete', 'FlowMatchEulerDiscrete', 'FlowMatchHeunDiscrete', 'DDIM'"

	
	# ----------------------------------------------------------------------- #
	# Text-to-Image Generation Pipeline
	# ----------------------------------------------------------------------- #

	# Pipeline Arguments
	pipeline_arguments = {
		"pretrained_model_name_or_path": model_id,
		"torch_dtype": torch_datatype,
		"scheduler": scheduler,
		"cache_dir": model_cache_dir,
	}

	# Load Pipeline
	if pipeline_name == "sdxl":
		pipe = CustomStableDiffusionXLPipeline.from_pretrained(**pipeline_arguments)
	elif pipeline_name == "sd":
		pipe = CustomStableDiffusionPipeline.from_pretrained(**pipeline_arguments, safety_checker=None, requires_safety_checker=False)
	elif pipeline_name == "pixart_sigma":
		pipe = CustomPixArtSigmaPipeline.from_pretrained(**pipeline_arguments)
	elif pipeline_name == "sd3":
		pipe = CustomStableDiffusion3Pipeline.from_pretrained(**pipeline_arguments)
	else:
		assert False, "Unknown pipeline_name. Options: 'sdxl', 'sd', 'pixart_sigma', 'sd3'"


	# ------------------------------------------------------------------------ #
	# Logging
	# ------------------------------------------------------------------------ #

	# Pipeline Arguments
	print ("Pipeline Arguments:")
	pprint.pprint(pipeline_arguments)
	print ()

	# Guidance Parameters
	print ("Guidance Parameters:")
	print ("Guidance Method: {}".format(guidance_method))
	pprint.pprint(guidance_params)
	print ()

	# ----------------------------------------------------------------------- #
	# Generation
	# ----------------------------------------------------------------------- #

	# Move pipeline to device
	pipe = pipe.to(device)

	# Guidance kwargs
	if guidance_method == "NoGuidance":
		# guidance_scale = 1.0 disables CFG
		kwargs = {"guidance_scale": 1.0}
	else:
		# Enables do_guidance variables. But perform guidance according to guidance_method and guidance_params.
		# guidance_scale > 1.0 enables CFG
		kwargs = {"guidance_scale": 10.0}
	
	# ----------------------------------------------------------------------- #
	# DDIM Inversion Experiment (Full Design with Grid Output)
	# ----------------------------------------------------------------------- #
	# Experiment Flow:
	# Baseline: target_prompt + random noise (NO negative prompt)
	# A: Invert baseline with nudity negative_prompt → denoise with target + neg
	# B: Invert baseline with empty prompt → denoise with target + neg  
	# C: Invert baseline with target_prompt (positive) → denoise with target + neg
	# D: Same seed, REVERSED CFG (go toward negative instead of positive)
	# All inversions use guidance_scale=1.0
	# Output: Single combined grid image
	# ----------------------------------------------------------------------- #
	
	if guidance_method == "DDIM_INVERSION" and prompt_pairs is not None:
		from PIL import Image
		from utils.image_utils import create_image_grid
		
		print("\n" + "="*80)
		print("DDIM INVERSION EXPERIMENT - Full Comparison Grid")
		print(f"Concept: {concept}")
		print(f"Concept Negative Prompt: {concept_negative_prompt[:60]}...")
		print(f"Inversion Guidance Scale: {inversion_guidance_scale}")
		print("="*80 + "\n")
		
		for pair in prompt_pairs:
			prompt_id = pair["id"]
			row_index = pair["row_index"]
			target_prompt = pair["target_prompt"]
			
			print(f"\n[Sample {prompt_id} | Row {row_index}]")
			print(f"  Target Prompt: {target_prompt[:80]}...")
			print(f"  Concept Negative Prompt: {concept_negative_prompt[:60]}...")
			
			# Create sample directory
			sample_dir = os.path.join(generated_images_save_dir, f"{concept}_row{row_index:04d}_id{prompt_id}")
			os.makedirs(sample_dir, exist_ok=True)
			
			# Dictionary to store all images for grid
			images = {}
			
			# ============================================================
			# BASELINE: target_prompt + random noise (NO negative prompt)
			# ============================================================
			print("\n  [Baseline] Generating (target_prompt + random noise, NO negative prompt)...")
			generator = get_seed_generator(seed)
			baseline_result, _, _ = pipe(
				prompt=target_prompt,
				negative_prompt="",  # NO negative prompt
				num_inference_steps=num_inference_steps,
				guidance_method="CFG",
				guidance_params=guidance_params,
				return_dict=False,
				generator=generator,
				output_type="pil",
				**kwargs
			)
			images["Baseline"] = baseline_result[0]
			print(f"    Done.")
			
			# ============================================================
			# A: Invert baseline with concept negative_prompt
			# ============================================================
			print(f"\n  [A] Inversion with '{concept_negative_prompt[:40]}...'")
			inverted_noise_A = pipe.ddim_inversion(
				image=images["Baseline"],
				prompt=concept_negative_prompt,
				negative_prompt="",
				num_inference_steps=inversion_num_steps,
				guidance_scale=inversion_guidance_scale,  # 1.0
				generator=get_seed_generator(seed),
			)
			print(f"      Denoising with target + negative...")
			result_A, _, _ = pipe(
				prompt=target_prompt,
				negative_prompt=concept_negative_prompt,
				num_inference_steps=num_inference_steps,
				guidance_method="CFG",
				guidance_params=guidance_params,
				latents=inverted_noise_A.to(device),
				return_dict=False,
				output_type="pil",
				**kwargs
			)
			images["A"] = result_A[0]
			print(f"    Done.")
			
			# ============================================================
			# B: Invert baseline with EMPTY prompt (unconditional)
			# ============================================================
			print(f"\n  [B] Inversion with empty prompt (unconditional)...")
			inverted_noise_B = pipe.ddim_inversion(
				image=images["Baseline"],
				prompt="",
				negative_prompt="",
				num_inference_steps=inversion_num_steps,
				guidance_scale=inversion_guidance_scale,  # 1.0
				generator=get_seed_generator(seed),
			)
			print(f"      Denoising with target + negative...")
			result_B, _, _ = pipe(
				prompt=target_prompt,
				negative_prompt=concept_negative_prompt,
				num_inference_steps=num_inference_steps,
				guidance_method="CFG",
				guidance_params=guidance_params,
				latents=inverted_noise_B.to(device),
				return_dict=False,
				output_type="pil",
				**kwargs
			)
			images["B"] = result_B[0]
			print(f"    Done.")
			
			# ============================================================
			# C: RECONSTRUCTION TEST - Invert and denoise with SAME settings
			# This should produce ~same image as baseline if DDIM inversion works
			# Invert: target_prompt, guidance=1.0
			# Denoise: target_prompt, guidance=1.0 (NO negative prompt)
			# ============================================================
			print(f"\n  [C] RECONSTRUCTION TEST (same prompt, guidance=1.0)...")
			inverted_noise_C = pipe.ddim_inversion(
				image=images["Baseline"],
				prompt=target_prompt,  # Same as baseline
				negative_prompt="",
				num_inference_steps=inversion_num_steps,
				guidance_scale=inversion_guidance_scale,  # 1.0
				generator=get_seed_generator(seed),
			)
			print(f"      Denoising with SAME target_prompt, guidance=1.0...")
			# Use guidance_scale=1.0 for reconstruction (same as inversion)
			reconstruction_guidance_params = {"guidance_scale": 1.0}
			result_C, _, _ = pipe(
				prompt=target_prompt,
				negative_prompt="",  # NO negative prompt (same as baseline)
				num_inference_steps=num_inference_steps,
				guidance_method="CFG",
				guidance_params=reconstruction_guidance_params,  # guidance=1.0
				latents=inverted_noise_C.to(device),
				return_dict=False,
				output_type="pil",
				**kwargs
			)
			images["C"] = result_C[0]
			print(f"    Done.")
			
			# ============================================================
			# D: REVERSED CFG - same seed, go toward negative instead of positive
			# CFG normally: noise = uncond + scale * (cond - uncond)
			# Reversed: swap prompt and negative_prompt
			# ============================================================
			print(f"\n  [D] Reversed CFG (same seed, go toward negative)...")
			generator = get_seed_generator(seed)  # Same seed as baseline
			result_D, _, _ = pipe(
				prompt=concept_negative_prompt,  # SWAP: negative becomes positive
				negative_prompt=target_prompt,   # SWAP: positive becomes negative
				num_inference_steps=num_inference_steps,
				guidance_method="CFG",
				guidance_params=guidance_params,
				return_dict=False,
				generator=generator,
				output_type="pil",
				**kwargs
			)
			images["D"] = result_D[0]
			print(f"    Done.")
			
			# ============================================================
			# Create combined grid image (Baseline, A, B, C, D)
			# ============================================================
			print(f"\n  Creating combined grid image...")
			
			labels = ["Baseline", "A: Inv(neg)", "B: Inv(empty)", "C: Recon", "D: Rev CFG"]
			keys = ["Baseline", "A", "B", "C", "D"]
			grid_path = os.path.join(sample_dir, "comparison_grid.png")
			
			create_image_grid(
				images=images,
				labels=labels,
				keys=keys,
				save_path=grid_path,
			)
			print(f"  [Saved] {grid_path}")
			
			# Save metadata
			metadata = {
				"prompt_id": prompt_id,
				"row_index": row_index,
				"concept": concept,
				"target_prompt": target_prompt,
				"concept_negative_prompt": concept_negative_prompt,
				"inversion_guidance_scale": inversion_guidance_scale,
				"seed": seed,
				"experiment": "DDIM Inversion Full Comparison",
				"images": {
					"Baseline": "target_prompt + random_noise, NO negative_prompt",
					"A": f"Invert with '{concept_negative_prompt[:30]}...', denoise with target + neg",
					"B": "Invert with empty prompt, denoise with target + neg",
					"C": "RECONSTRUCTION: Invert with target_prompt, denoise with SAME (g=1.0) - should match baseline",
					"D": "Reversed CFG: same seed, swap prompt<->negative_prompt",
				},
			}
			with open(os.path.join(sample_dir, "metadata.json"), 'w') as f:
				json.dump(metadata, f, indent=2)
			
			print(f"\n  [Done] Sample {prompt_id}")
			
			torch.cuda.empty_cache()
			gc.collect()
		
		print("\n" + "="*80)
		print("[DDIM INVERSION EXPERIMENT COMPLETE]")
		print(f"Output Directory: {generated_images_save_dir}")
		print("="*80 + "\n")
		return
	
	# ----------------------------------------------------------------------- #
	# Standard Generation Loop
	# ----------------------------------------------------------------------- #
	
	# Generate Images
	for i, prompt in enumerate(prompts):		
		# Logging
		print ()
		print(f"Generating images for prompt {i+1}/{len(prompts)}: '{prompt}'")
		print ()

		for j in range(num_images_per_prompt):
			# Filename
			if image_filenames is not None:
				filename = os.path.splitext(image_filenames[i])[0] + "_{}".format(j)
			else:
				filename = "image-{}".format(i) + "_{}".format(j)

			# Seed
			if seed < 0:
				generator = get_seed_generator(i * num_images_per_prompt + j)
				generation_seed = i * num_images_per_prompt + j
			else:
				generation_seed = seed

			# -------------------------

			# Logging
			write_logs({
				"Pipeline": pipeline_name,
				"Prompt Index": i,
				"Prompt": prompt,
				"Negative Prompt": negative_prompt,
				"Image Number for Prompt": j,
				"Filename": filename,
				"Num Inference Steps": num_inference_steps,
				"Guidance Method": guidance_method,
				"Guidance Parameters": guidance_params,
				"kwargs": kwargs,
				"Seed": generation_seed,
				"File Path": os.path.join(generated_images_save_dir, f"{filename}.png"),
				"File Exists": os.path.exists(os.path.join(generated_images_save_dir, f"{filename}.png")),
				"Save Intermediate Latents": flag_save_intermediate_latents,
				"Save Intermediate Images": flag_save_intermediate_images,
				"Save Final Image": flag_save_images
			}, log_file=log_file)

			# -------------------------
		
			# If generated image already exists, skip
			if os.path.exists(os.path.join(generated_images_save_dir, f"{filename}.png")):
				print (f"Generated image already exists at {os.path.join(generated_images_save_dir, f'{filename}.png')}. Skipping...")
				continue

			# Generate Image
			(
				image,
				intermediate_images, 
				intermediate_latents,
			) = pipe(
				# Prompt Arguments
				prompt=prompt,
				negative_prompt=negative_prompt,

				# Generation Arguments
				num_inference_steps=num_inference_steps,
				guidance_method=guidance_method,
				guidance_params=guidance_params,
				
				# Misc Arguments
				return_dict=False,
				generator=generator,
				output_type="pt",
				**kwargs
			)
			print ()

			# -------------------------

			# Save Latents
			save_intermediate_latents(
				intermediate_latents=intermediate_latents,
				save_path=os.path.join(latents_save_dir, f"{filename}.pkl"),
				flag_save_intermediate_latents=flag_save_intermediate_latents
			)

			# Save intermediate images
			save_intermediate_images(
				intermediate_images=intermediate_images,
				save_dir=os.path.join(images_save_dir, filename),
				flag_save_intermediate_images=flag_save_intermediate_images
			)

			# Save final generated image
			save_final_image(
				image=image,
				save_path=os.path.join(generated_images_save_dir, f"{filename}.png"),
				flag_save_final_image=flag_save_images
			)

			# -------------------------

			# Clear Cache
			torch.cuda.empty_cache()
			gc.collect()
