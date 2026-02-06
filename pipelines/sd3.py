# Importing Libraries
import torch

import diffusers
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils import (
	USE_PEFT_BACKEND,
	is_torch_xla_available,
	logging,
	replace_example_docstring,
	scale_lora_layers,
	unscale_lora_layers,
)

import os, sys, warnings
warnings.filterwarnings("ignore")
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import copy
from pipelines.src.pipeline_stable_diffusion_3 import StableDiffusion3Pipeline
from pipelines.src.pipeline_stable_diffusion_3 import retrieve_timesteps

if is_torch_xla_available():
	import torch_xla.core.xla_model as xm
	XLA_AVAILABLE = True
else:
	XLA_AVAILABLE = False


class CustomStableDiffusion3Pipeline(StableDiffusion3Pipeline):
	"""
	Custom Stable Diffusion 3 Pipeline for Concept Erasure testing.
	
	This pipeline extends the base SD3 pipeline with custom guidance methods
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
		pooled_prompt_embeds: any,

		# Guidance Arguments
		guidance_scale: float,
	):
		"""
		Classifier Free Guidance (CFG)
		
		Standard CFG implementation for SD3.
		
		Args:
			latents: Current latent representations
			t: Current timestep
			prompt_embeds: Text embeddings (combined CLIP + T5)
			pooled_prompt_embeds: Pooled prompt embeddings
			guidance_scale: CFG scale factor
		
		Returns:
			Updated latents after one denoising step
		"""
		# --------------------------------------------------
		
		# Expand the latents if we are doing classifier free guidance
		if self.do_classifier_free_guidance:
			latent_model_input = torch.cat([latents] * 2)
		else:
			latent_model_input = latents

		# --------------------------------------------------

		# Broadcast timestep to batch dimension
		timestep = t.expand(latent_model_input.shape[0])

		# --------------------------------------------------

		# Predict the noise model output
		noise_pred = self.transformer(
			hidden_states=latent_model_input,
			timestep=timestep,
			encoder_hidden_states=prompt_embeds,
			pooled_projections=pooled_prompt_embeds,
			joint_attention_kwargs=self.joint_attention_kwargs,
			return_dict=False,
		)[0]

		# --------------------------------------------------

		# Perform guidance
		if self.do_classifier_free_guidance:
			noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
			noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

		# --------------------------------------------------

		# Compute the previous noisy sample x_t -> x_t-1
		latents_dtype = latents.dtype
		latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

		if latents.dtype != latents_dtype:
			if torch.backends.mps.is_available():
				latents = latents.to(latents_dtype)

		return latents


	# ----------------------------------------------------------------------------------------------------
	# Pipeline Call
	# ----------------------------------------------------------------------------------------------------

	@torch.no_grad()
	def __call__(
		self,

		# Prompt Arguments
		prompt: Union[str, List[str]] = None,
		prompt_2: Optional[Union[str, List[str]]] = None,
		prompt_3: Optional[Union[str, List[str]]] = None,
		negative_prompt: Optional[Union[str, List[str]]] = None,
		negative_prompt_2: Optional[Union[str, List[str]]] = None,
		negative_prompt_3: Optional[Union[str, List[str]]] = None,

		# Guidance Arguments
		num_inference_steps: int = 28,
		guidance_method: str = "CFG",
		guidance_params: dict = None,

		# Misc Arguments
		height: Optional[int] = None,
		width: Optional[int] = None,
		sigmas: Optional[List[float]] = None,
		guidance_scale: float = 7.0,
		num_images_per_prompt: Optional[int] = 1,
		generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
		latents: Optional[torch.FloatTensor] = None,
		prompt_embeds: Optional[torch.FloatTensor] = None,
		negative_prompt_embeds: Optional[torch.FloatTensor] = None,
		pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
		negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
		ip_adapter_image: Optional[PipelineImageInput] = None,
		ip_adapter_image_embeds: Optional[torch.Tensor] = None,
		output_type: Optional[str] = "pil",
		return_dict: bool = True,
		joint_attention_kwargs: Optional[Dict[str, Any]] = None,
		clip_skip: Optional[int] = None,
		callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
		callback_on_step_end_tensor_inputs: List[str] = ["latents"],
		max_sequence_length: int = 256,
		skip_guidance_layers: List[int] = None,
		skip_layer_guidance_scale: float = 2.8,
		skip_layer_guidance_stop: float = 0.2,
		skip_layer_guidance_start: float = 0.01,
		mu: Optional[float] = None,
		**kwargs,
	):
		"""
		Function invoked when calling the pipeline for generation.

		Args:
			prompt (`str` or `List[str]`, *optional*):
				The prompt or prompts to guide the image generation.
			prompt_2 (`str` or `List[str]`, *optional*):
				The prompt for the second text encoder.
			prompt_3 (`str` or `List[str]`, *optional*):
				The prompt for the third text encoder (T5).
			negative_prompt (`str` or `List[str]`, *optional*):
				The prompt not to guide the image generation.
			negative_prompt_2 (`str` or `List[str]`, *optional*):
				Negative prompt for second encoder.
			negative_prompt_3 (`str` or `List[str]`, *optional*):
				Negative prompt for third encoder.
			num_inference_steps (`int`, *optional*, defaults to 28):
				The number of denoising steps.
			guidance_method (`str`, *optional*, defaults to `"CFG"`):
				The guidance method to use. Options: "NoGuidance", "CFG".
			guidance_params (`dict`, *optional*):
				The parameters for the guidance method.
			height (`int`, *optional*):
				The height in pixels of the generated image.
			width (`int`, *optional*):
				The width in pixels of the generated image.
			sigmas (`List[float]`, *optional*):
				Custom sigmas for the denoising process.
			guidance_scale (`float`, *optional*, defaults to 7.0):
				Guidance scale as defined in Classifier-Free Diffusion Guidance.
			num_images_per_prompt (`int`, *optional*, defaults to 1):
				The number of images to generate per prompt.
			generator (`torch.Generator`, *optional*):
				Generator for reproducibility.
			latents (`torch.FloatTensor`, *optional*):
				Pre-generated noisy latents.
			output_type (`str`, *optional*, defaults to `"pil"`):
				The output format of the generated image.
			max_sequence_length (`int`, *optional*, defaults to 256):
				Maximum sequence length for the prompt.

		Returns:
			`tuple`: A tuple containing:
				- Generated PIL images
				- List of intermediate PIL images (one per timestep)
				- List of intermediate latent tensors (one per timestep)
		"""
		# --------------------------------------------------
		# 1. Setup
		# --------------------------------------------------

		height = height or self.default_sample_size * self.vae_scale_factor
		width = width or self.default_sample_size * self.vae_scale_factor

		if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
			callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

		# Check inputs
		self.check_inputs(
			prompt,
			prompt_2,
			prompt_3,
			height,
			width,
			negative_prompt=negative_prompt,
			negative_prompt_2=negative_prompt_2,
			negative_prompt_3=negative_prompt_3,
			prompt_embeds=prompt_embeds,
			negative_prompt_embeds=negative_prompt_embeds,
			pooled_prompt_embeds=pooled_prompt_embeds,
			negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
			callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
			max_sequence_length=max_sequence_length,
		)

		self._guidance_scale = guidance_scale
		self._skip_layer_guidance_scale = skip_layer_guidance_scale
		self._clip_skip = clip_skip
		self._joint_attention_kwargs = joint_attention_kwargs
		self._interrupt = False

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

		lora_scale = (
			self.joint_attention_kwargs.get("scale", None) if self.joint_attention_kwargs is not None else None
		)

		# --------------------------------------------------
		# 3. Encode input prompt
		# --------------------------------------------------

		(
			prompt_embeds,
			negative_prompt_embeds,
			pooled_prompt_embeds,
			negative_pooled_prompt_embeds,
		) = self.encode_prompt(
			prompt=prompt,
			prompt_2=prompt_2,
			prompt_3=prompt_3,
			negative_prompt=negative_prompt,
			negative_prompt_2=negative_prompt_2,
			negative_prompt_3=negative_prompt_3,
			do_classifier_free_guidance=self.do_classifier_free_guidance,
			prompt_embeds=prompt_embeds,
			negative_prompt_embeds=negative_prompt_embeds,
			pooled_prompt_embeds=pooled_prompt_embeds,
			negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
			device=device,
			clip_skip=self.clip_skip,
			num_images_per_prompt=num_images_per_prompt,
			max_sequence_length=max_sequence_length,
			lora_scale=lora_scale,
		)

		if self.do_classifier_free_guidance:
			if skip_guidance_layers is not None:
				original_prompt_embeds = prompt_embeds
				original_pooled_prompt_embeds = pooled_prompt_embeds
			prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
			pooled_prompt_embeds = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)

		# --------------------------------------------------
		# 4. Prepare latent variables
		# --------------------------------------------------

		num_channels_latents = self.transformer.config.in_channels
		latents = self.prepare_latents(
			batch_size * num_images_per_prompt,
			num_channels_latents,
			height,
			width,
			prompt_embeds.dtype,
			device,
			generator,
			latents,
		)

		# --------------------------------------------------
		# 5. Prepare timesteps
		# --------------------------------------------------

		scheduler_kwargs = {}
		if self.scheduler.config.get("use_dynamic_shifting", None) and mu is None:
			_, _, latent_height, latent_width = latents.shape
			image_seq_len = (latent_height // self.transformer.config.patch_size) * (
				latent_width // self.transformer.config.patch_size
			)
			from pipelines.src.pipeline_stable_diffusion_3 import calculate_shift
			mu = calculate_shift(
				image_seq_len,
				self.scheduler.config.get("base_image_seq_len", 256),
				self.scheduler.config.get("max_image_seq_len", 4096),
				self.scheduler.config.get("base_shift", 0.5),
				self.scheduler.config.get("max_shift", 1.16),
			)
			scheduler_kwargs["mu"] = mu
		elif mu is not None:
			scheduler_kwargs["mu"] = mu

		timesteps, num_inference_steps = retrieve_timesteps(
			self.scheduler,
			num_inference_steps,
			device,
			sigmas=sigmas,
			**scheduler_kwargs,
		)

		num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
		self._num_timesteps = len(timesteps)

		# --------------------------------------------------
		# 6. Prepare IP adapter image embeddings
		# --------------------------------------------------

		if (ip_adapter_image is not None and self.is_ip_adapter_active) or ip_adapter_image_embeds is not None:
			ip_adapter_image_embeds = self.prepare_ip_adapter_image_embeds(
				ip_adapter_image,
				ip_adapter_image_embeds,
				device,
				batch_size * num_images_per_prompt,
				self.do_classifier_free_guidance,
			)

			if self.joint_attention_kwargs is None:
				self._joint_attention_kwargs = {"ip_adapter_image_embeds": ip_adapter_image_embeds}
			else:
				self._joint_attention_kwargs.update(ip_adapter_image_embeds=ip_adapter_image_embeds)

		# --------------------------------------------------
		# 7. Initialize intermediate storage
		# --------------------------------------------------

		intermediate_images = []
		intermediate_latents = []

		# --------------------------------------------------
		# 8. Denoising loop
		# --------------------------------------------------

		with self.progress_bar(total=num_inference_steps) as progress_bar:
			for i, t in enumerate(timesteps):
				if self.interrupt:
					continue

				# --------------------------------------------------
				# Select guidance method
				# --------------------------------------------------

				if guidance_method == "NoGuidance":
					# Single model evaluation with text conditioning
					latent_model_input = latents
					timestep = t.expand(latent_model_input.shape[0])

					# Use only conditional embeddings (no negative)
					if self.do_classifier_free_guidance:
						_, cond_prompt_embeds = prompt_embeds.chunk(2)
						_, cond_pooled_prompt_embeds = pooled_prompt_embeds.chunk(2)
					else:
						cond_prompt_embeds = prompt_embeds
						cond_pooled_prompt_embeds = pooled_prompt_embeds

					noise_pred = self.transformer(
						hidden_states=latent_model_input,
						timestep=timestep,
						encoder_hidden_states=cond_prompt_embeds,
						pooled_projections=cond_pooled_prompt_embeds,
						joint_attention_kwargs=self.joint_attention_kwargs,
						return_dict=False,
					)[0]

					latents_dtype = latents.dtype
					latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

					if latents.dtype != latents_dtype:
						if torch.backends.mps.is_available():
							latents = latents.to(latents_dtype)

				elif guidance_method == "CFG":
					latents = self.CFG(
						latents=latents,
						t=t,
						prompt_embeds=prompt_embeds,
						pooled_prompt_embeds=pooled_prompt_embeds,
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
					decoded_latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
					intermediate_image = self.vae.decode(decoded_latents, return_dict=False)[0]
					intermediate_image = self.image_processor.postprocess(intermediate_image, output_type="pil")
					intermediate_images.append(intermediate_image)

				# --------------------------------------------------
				# Callback and progress
				# --------------------------------------------------

				if callback_on_step_end is not None:
					callback_kwargs = {}
					for k in callback_on_step_end_tensor_inputs:
						callback_kwargs[k] = locals()[k]
					callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

					latents = callback_outputs.pop("latents", latents)
					prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
					pooled_prompt_embeds = callback_outputs.pop("pooled_prompt_embeds", pooled_prompt_embeds)

				if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
					progress_bar.update()

				if XLA_AVAILABLE:
					xm.mark_step()

		# --------------------------------------------------
		# 9. Post-processing
		# --------------------------------------------------

		if output_type == "latent":
			image = latents
		else:
			latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
			image = self.vae.decode(latents, return_dict=False)[0]
			image = self.image_processor.postprocess(image, output_type=output_type)

		# Offload all models
		self.maybe_free_model_hooks()

		# --------------------------------------------------
		# Return results
		# --------------------------------------------------

		return (image, intermediate_images, intermediate_latents)
