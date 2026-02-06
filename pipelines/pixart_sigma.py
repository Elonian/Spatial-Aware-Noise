# Importing Libraries
import torch

import diffusers
from diffusers.image_processor import PixArtImageProcessor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
from diffusers.schedulers import EulerDiscreteScheduler
from diffusers.utils import (
	BACKENDS_MAPPING,
	deprecate,
	is_bs4_available,
	is_ftfy_available,
	is_torch_xla_available,
	logging,
	replace_example_docstring,
)

import os, sys, warnings
warnings.filterwarnings("ignore")
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import copy
from pipelines.src.pipeline_pixart_sigma import PixArtSigmaPipeline
from pipelines.src.pipeline_pixart_sigma import (
	ASPECT_RATIO_2048_BIN, ASPECT_RATIO_1024_BIN, ASPECT_RATIO_512_BIN, ASPECT_RATIO_256_BIN, 
	retrieve_timesteps
)

if is_torch_xla_available():
	import torch_xla.core.xla_model as xm
	XLA_AVAILABLE = True
else:
	XLA_AVAILABLE = False


class CustomPixArtSigmaPipeline(PixArtSigmaPipeline):
	"""
	Custom PixArt-Sigma Pipeline for Concept Erasure testing.
	
	This pipeline extends the base PixArt-Sigma pipeline with custom guidance methods
	for testing concept erasure techniques.
	"""

	# ----------------------------------------------------------------------------------------------------
	# Classifier Free Guidance
	# Paper: https://arxiv.org/pdf/2207.12598
	# ----------------------------------------------------------------------------------------------------

	@torch.no_grad()
	def CFG(
		self,

		# Default Arguments
		latents: any,
		t: any,
		prompt_embeds: any,
		prompt_attention_mask: any,
		added_cond_kwargs: any,
		extra_step_kwargs: dict,
		latent_channels: int,

		# Guidance Arguments
		do_classifier_free_guidance: bool,
		guidance_scale: float,
	):
		"""
		Classifier Free Guidance (CFG)
		
		Standard CFG implementation for PixArt-Sigma.
		
		Args:
			latents: Current latent representations
			t: Current timestep
			prompt_embeds: Text embeddings (T5)
			prompt_attention_mask: Attention mask for prompt
			added_cond_kwargs: Additional conditioning kwargs (resolution, aspect_ratio)
			extra_step_kwargs: Extra step kwargs for scheduler
			latent_channels: Number of latent channels
			do_classifier_free_guidance: Whether to use CFG
			guidance_scale: CFG scale factor
		
		Returns:
			Updated latents after one denoising step
		"""
		# --------------------------------------------------
		
		# Expand the latents if we are doing classifier free guidance
		if do_classifier_free_guidance:
			latent_model_input = torch.cat([latents] * 2)
		else:
			latent_model_input = latents

		# Scale the model input according to the scheduler
		latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

		# --------------------------------------------------

		# Timestep
		current_timestep = t
		if not torch.is_tensor(current_timestep):
			is_mps = latent_model_input.device.type == "mps"
			is_npu = latent_model_input.device.type == "npu"
			if isinstance(current_timestep, float):
				dtype = torch.float32 if (is_mps or is_npu) else torch.float64
			else:
				dtype = torch.int32 if (is_mps or is_npu) else torch.int64
			current_timestep = torch.tensor([current_timestep], dtype=dtype, device=latent_model_input.device)
		elif len(current_timestep.shape) == 0:
			current_timestep = current_timestep[None].to(latent_model_input.device)
		# broadcast to batch dimension in a way that's compatible with ONNX/Core ML
		current_timestep = current_timestep.expand(latent_model_input.shape[0])

		# --------------------------------------------------

		# Predict the noise model_output
		noise_pred = self.transformer(
			latent_model_input,
			encoder_hidden_states=prompt_embeds,
			encoder_attention_mask=prompt_attention_mask,
			timestep=current_timestep,
			added_cond_kwargs=added_cond_kwargs,
			return_dict=False,
		)[0]

		# --------------------------------------------------

		# Perform guidance
		if do_classifier_free_guidance:
			noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
			noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

		# --------------------------------------------------

		# Learned sigma
		if self.transformer.config.out_channels // 2 == latent_channels:
			noise_pred = noise_pred.chunk(2, dim=1)[0]
		else:
			noise_pred = noise_pred

		# --------------------------------------------------

		# Compute the previous noisy sample x_t -> x_t-1
		latents = self.scheduler.step(
			noise_pred,
			t,
			latents,
			**extra_step_kwargs,
			return_dict=False
		)[0]
		
		return latents


	# ----------------------------------------------------------------------------------------------------
	# Pipeline Call
	# ----------------------------------------------------------------------------------------------------

	@torch.no_grad()
	def __call__(
		self,

		# Prompt Arguments
		prompt: Union[str, List[str]] = None,
		negative_prompt: str = "",

		# Guidance Arguments
		num_inference_steps: int = 20,
		guidance_method: str = "CFG",
		guidance_params: dict = None,

		# Misc Arguments
		timesteps: List[int] = None,
		sigmas: List[float] = None,
		guidance_scale: float = 4.5,
		num_images_per_prompt: Optional[int] = 1,
		height: Optional[int] = None,
		width: Optional[int] = None,
		eta: float = 0.0,
		generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
		latents: Optional[torch.Tensor] = None,
		prompt_embeds: Optional[torch.Tensor] = None,
		prompt_attention_mask: Optional[torch.Tensor] = None,
		negative_prompt_embeds: Optional[torch.Tensor] = None,
		negative_prompt_attention_mask: Optional[torch.Tensor] = None,
		output_type: Optional[str] = "pil",
		return_dict: bool = True,
		callback: Optional[Callable[[int, int, torch.Tensor], None]] = None,
		callback_steps: int = 1,
		clean_caption: bool = True,
		use_resolution_binning: bool = True,
		max_sequence_length: int = 300,
		**kwargs,
	) -> Union[ImagePipelineOutput, Tuple]:
		"""
		Function invoked when calling the pipeline for generation.

		Args:
			prompt (`str` or `List[str]`, *optional*):
				The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
			negative_prompt (`str` or `List[str]`, *optional*):
				The prompt or prompts not to guide the image generation. For PixArt-Sigma, this should typically be "".
			num_inference_steps (`int`, *optional*, defaults to 20):
				The number of denoising steps.
			guidance_method (`str`, *optional*, defaults to `"CFG"`):
				The guidance method to use. Options: "NoGuidance", "CFG".
			guidance_params (`dict`, *optional*):
				The parameters for the guidance method.
			timesteps (`List[int]`, *optional*):
				Custom timesteps to use for the denoising process.
			sigmas (`List[float]`, *optional*):
				Custom sigmas to use for the denoising process.
			guidance_scale (`float`, *optional*, defaults to 4.5):
				Guidance scale as defined in Classifier-Free Diffusion Guidance.
			num_images_per_prompt (`int`, *optional*, defaults to 1):
				The number of images to generate per prompt.
			height (`int`, *optional*, defaults to self.transformer.config.sample_size * self.vae_scale_factor):
				The height in pixels of the generated image.
			width (`int`, *optional*, defaults to self.transformer.config.sample_size * self.vae_scale_factor):
				The width in pixels of the generated image.
			eta (`float`, *optional*, defaults to 0.0):
				Corresponds to parameter eta (η) in the DDIM paper.
			generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
				One or a list of torch generator(s) to make generation deterministic.
			latents (`torch.Tensor`, *optional*):
				Pre-generated noisy latents.
			prompt_embeds (`torch.Tensor`, *optional*):
				Pre-generated text embeddings.
			prompt_attention_mask (`torch.Tensor`, *optional*):
				Pre-generated attention mask for text embeddings.
			negative_prompt_embeds (`torch.Tensor`, *optional*):
				Pre-generated negative text embeddings.
			negative_prompt_attention_mask (`torch.Tensor`, *optional*):
				Pre-generated attention mask for negative text embeddings.
			output_type (`str`, *optional*, defaults to `"pil"`):
				The output format of the generated image.
			return_dict (`bool`, *optional*, defaults to `True`):
				Whether or not to return a `ImagePipelineOutput` instead of a plain tuple.
			callback (`Callable`, *optional*):
				A function that will be called every `callback_steps` steps during inference.
			callback_steps (`int`, *optional*, defaults to 1):
				The frequency at which the `callback` function will be called.
			clean_caption (`bool`, *optional*, defaults to `True`):
				Whether or not to clean the caption before creating embeddings.
			use_resolution_binning (`bool`, *optional*, defaults to `True`):
				If set to `True`, the requested height and width are first mapped to the closest resolutions.
			max_sequence_length (`int`, *optional*, defaults to 300):
				Maximum sequence length to use with the prompt.

		Returns:
			`tuple`: A tuple containing:
				- Generated PIL images
				- List of intermediate PIL images (one per timestep)
				- List of intermediate latent tensors (one per timestep)
		"""
		# --------------------------------------------------
		# 1. Check inputs. Raise error if not correct
		# --------------------------------------------------

		height = height or self.transformer.config.sample_size * self.vae_scale_factor
		width = width or self.transformer.config.sample_size * self.vae_scale_factor
		
		if use_resolution_binning:
			if self.transformer.config.sample_size == 256:
				aspect_ratio_bin = ASPECT_RATIO_2048_BIN
			elif self.transformer.config.sample_size == 128:
				aspect_ratio_bin = ASPECT_RATIO_1024_BIN
			elif self.transformer.config.sample_size == 64:
				aspect_ratio_bin = ASPECT_RATIO_512_BIN
			elif self.transformer.config.sample_size == 32:
				aspect_ratio_bin = ASPECT_RATIO_256_BIN
			else:
				raise ValueError("Invalid sample size")
			orig_height, orig_width = height, width
			height, width = self.image_processor.classify_height_width_bin(height, width, ratios=aspect_ratio_bin)

		self.check_inputs(
			prompt,
			height,
			width,
			negative_prompt,
			callback_steps,
			prompt_embeds,
			negative_prompt_embeds,
			prompt_attention_mask,
			negative_prompt_attention_mask,
		)

		# --------------------------------------------------
		# 2. Define call parameters
		# --------------------------------------------------

		if prompt is not None and isinstance(prompt, str):
			batch_size = 1
		elif prompt is not None and isinstance(prompt, list):
			batch_size = len(prompt)
		else:
			batch_size = prompt_embeds.shape[0]

		device = self._execution_device

		# here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
		# of the Imagen paper: https://huggingface.co/papers/2205.11487 . `guidance_scale = 1`
		# corresponds to doing no classifier free guidance.
		do_classifier_free_guidance = guidance_scale > 1.0

		# --------------------------------------------------
		# 3. Encode input prompt
		# --------------------------------------------------

		(
			prompt_embeds,
			prompt_attention_mask,
			negative_prompt_embeds,
			negative_prompt_attention_mask,
		) = self.encode_prompt(
			prompt,
			do_classifier_free_guidance,
			negative_prompt=negative_prompt,
			num_images_per_prompt=num_images_per_prompt,
			device=device,
			prompt_embeds=prompt_embeds,
			negative_prompt_embeds=negative_prompt_embeds,
			prompt_attention_mask=prompt_attention_mask,
			negative_prompt_attention_mask=negative_prompt_attention_mask,
			clean_caption=clean_caption,
			max_sequence_length=max_sequence_length,
		)

		if do_classifier_free_guidance:
			prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
			prompt_attention_mask = torch.cat([negative_prompt_attention_mask, prompt_attention_mask], dim=0)

		# --------------------------------------------------
		# 4. Prepare timesteps
		# --------------------------------------------------

		timesteps, num_inference_steps = retrieve_timesteps(
			self.scheduler, num_inference_steps, device, timesteps, sigmas
		)

		# --------------------------------------------------
		# 5. Prepare latent variables
		# --------------------------------------------------

		latent_channels = self.transformer.config.in_channels
		latents = self.prepare_latents(
			batch_size * num_images_per_prompt,
			latent_channels,
			height,
			width,
			prompt_embeds.dtype,
			device,
			generator,
			latents,
		)

		# --------------------------------------------------
		# 6. Prepare extra step kwargs
		# --------------------------------------------------

		extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

		# --------------------------------------------------
		# 6.1. Prepare micro-conditions
		# --------------------------------------------------

		added_cond_kwargs = {"resolution": None, "aspect_ratio": None}

		# --------------------------------------------------
		# 7. Initialize intermediate storage
		# --------------------------------------------------

		intermediate_images = []
		intermediate_latents = []

		# --------------------------------------------------
		# 8. Denoising loop
		# --------------------------------------------------

		num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)

		with self.progress_bar(total=num_inference_steps) as progress_bar:
			for i, t in enumerate(timesteps):
				
				# --------------------------------------------------
				# Select guidance method
				# --------------------------------------------------

				if guidance_method == "NoGuidance":
					# Single model evaluation with text conditioning
					latent_model_input = self.scheduler.scale_model_input(latents, t)
					
					# Timestep preparation
					current_timestep = t
					if not torch.is_tensor(current_timestep):
						is_mps = latent_model_input.device.type == "mps"
						is_npu = latent_model_input.device.type == "npu"
						if isinstance(current_timestep, float):
							dtype = torch.float32 if (is_mps or is_npu) else torch.float64
						else:
							dtype = torch.int32 if (is_mps or is_npu) else torch.int64
						current_timestep = torch.tensor([current_timestep], dtype=dtype, device=latent_model_input.device)
					elif len(current_timestep.shape) == 0:
						current_timestep = current_timestep[None].to(latent_model_input.device)
					current_timestep = current_timestep.expand(latent_model_input.shape[0])

					# Use only conditional embeddings (no negative)
					if do_classifier_free_guidance:
						# Split embeddings - take only the conditional part
						_, cond_prompt_embeds = prompt_embeds.chunk(2)
						_, cond_prompt_attention_mask = prompt_attention_mask.chunk(2)
					else:
						cond_prompt_embeds = prompt_embeds
						cond_prompt_attention_mask = prompt_attention_mask

					noise_pred = self.transformer(
						latent_model_input,
						encoder_hidden_states=cond_prompt_embeds,
						encoder_attention_mask=cond_prompt_attention_mask,
						timestep=current_timestep,
						added_cond_kwargs=added_cond_kwargs,
						return_dict=False,
					)[0]

					# Learned sigma
					if self.transformer.config.out_channels // 2 == latent_channels:
						noise_pred = noise_pred.chunk(2, dim=1)[0]

					latents = self.scheduler.step(
						noise_pred,
						t,
						latents,
						**extra_step_kwargs,
						return_dict=False
					)[0]

				elif guidance_method == "CFG":
					latents = self.CFG(
						latents=latents,
						t=t,
						prompt_embeds=prompt_embeds,
						prompt_attention_mask=prompt_attention_mask,
						added_cond_kwargs=added_cond_kwargs,
						extra_step_kwargs=extra_step_kwargs,
						latent_channels=latent_channels,
						do_classifier_free_guidance=do_classifier_free_guidance,
						guidance_scale=guidance_scale,
					)

				else:
					raise ValueError(f"Unknown guidance method: {guidance_method}")

				# --------------------------------------------------
				# Store intermediate results
				# --------------------------------------------------

				intermediate_latents.append(latents.clone())

				# Decode intermediate latents to images
				with torch.no_grad():
					intermediate_image = self.vae.decode(
						latents.to(self.vae.dtype) / self.vae.config.scaling_factor,
						return_dict=False
					)[0]
					if use_resolution_binning:
						intermediate_image = self.image_processor.resize_and_crop_tensor(intermediate_image, orig_width, orig_height)
					intermediate_image = self.image_processor.postprocess(intermediate_image, output_type="pil")
					intermediate_images.append(intermediate_image)

				# --------------------------------------------------
				# Update progress bar and callback
				# --------------------------------------------------

				if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
					progress_bar.update()
					if callback is not None and i % callback_steps == 0:
						step_idx = i // getattr(self.scheduler, "order", 1)
						callback(step_idx, t, latents)

				if XLA_AVAILABLE:
					xm.mark_step()

		# --------------------------------------------------
		# 9. Post-processing
		# --------------------------------------------------

		if not output_type == "latent":
			image = self.vae.decode(latents.to(self.vae.dtype) / self.vae.config.scaling_factor, return_dict=False)[0]
			if use_resolution_binning:
				image = self.image_processor.resize_and_crop_tensor(image, orig_width, orig_height)
		else:
			image = latents

		if not output_type == "latent":
			image = self.image_processor.postprocess(image, output_type=output_type)

		# Offload all models
		self.maybe_free_model_hooks()

		# --------------------------------------------------
		# Return results
		# --------------------------------------------------

		return (image, intermediate_images, intermediate_latents)
