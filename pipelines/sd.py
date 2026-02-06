# Importing Libraries
import torch
import numpy as np
from PIL import Image

import diffusers
try:
    from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
except ImportError:
    MultiPipelineCallbacks = None
    PipelineCallback = None
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.schedulers import EulerDiscreteScheduler, DDIMScheduler, DDIMInverseScheduler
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
from typing import Callable, List, Optional, Tuple, Union, Dict, Any
import copy
from pipelines.src.pipeline_stable_diffusion import StableDiffusionPipeline
from pipelines.src.pipeline_stable_diffusion import (
        retrieve_timesteps,
        rescale_noise_cfg
)
from tqdm import tqdm
class CustomStableDiffusionPipeline(StableDiffusionPipeline):
	"""
	Custom Stable Diffusion 1.5 Pipeline for Concept Erasure testing.
	
	This pipeline extends the base SD 1.5 pipeline with custom guidance methods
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
		timestep_cond: any,
		added_cond_kwargs: any,
		extra_step_kwargs: any,

		# Guidance Arguments
		guidance_scale: float,
	):
		"""
		Classifier Free Guidance (CFG)
		
		Standard CFG implementation for diffusion models.
		
		Args:
			latents: Current latent representations
			t: Current timestep
			prompt_embeds: Text embeddings
			timestep_cond: Timestep conditioning
			added_cond_kwargs: Additional conditioning kwargs
			extra_step_kwargs: Extra step kwargs for scheduler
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

		# Scale the model input according to the scheduler
		latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

		# --------------------------------------------------

		# Predict the noise residual
		noise_pred = self.unet(
			latent_model_input,
			t,
			encoder_hidden_states=prompt_embeds,
			timestep_cond=timestep_cond,
			cross_attention_kwargs=self.cross_attention_kwargs,
			added_cond_kwargs=added_cond_kwargs,
			return_dict=False,
		)[0]

		# --------------------------------------------------

		# Perform guidance
		if self.do_classifier_free_guidance:
			noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
			noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

		# Guidance rescale: Based on 3.4. in https://huggingface.co/papers/2305.08891
		if self.do_classifier_free_guidance and self.guidance_rescale > 0.0:
			noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=self.guidance_rescale)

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
	# DDIM Inversion using DDIMInverseScheduler
	# Based on: https://huggingface.co/docs/diffusers/api/schedulers/ddim_inverse
	# ----------------------------------------------------------------------------------------------------

	@torch.no_grad()
	def ddim_inversion(
		self,
		image: any,
		prompt: str = "",
		negative_prompt: str = "",
		num_inference_steps: int = 50,
		guidance_scale: float = 1.0,
		generator: any = None,
	):
		"""
		DDIM Inversion using DDIMInverseScheduler - Extract noise z_T from an image.
		
		For proper reconstruction:
		- If you invert with prompt P at guidance_scale G
		- Then denoise with SAME prompt P at SAME guidance_scale G  
		- You should get back approximately the same image
		
		Args:
			image: Input image (PIL or tensor)
			prompt: Conditioning prompt for inversion
			negative_prompt: Negative prompt for inversion  
			num_inference_steps: Number of inversion steps
			guidance_scale: Guidance scale for inversion (use same as denoising for reconstruction)
			generator: Random generator for reproducibility
		
		Returns:
			Inverted noise latent z_T
		"""
		device = self._execution_device
		
		# Preprocess image
		if not isinstance(image, torch.Tensor):
			image_tensor = self.image_processor.preprocess(image)
		else:
			image_tensor = image
		image_tensor = image_tensor.to(device=device, dtype=self.vae.dtype)
		
		# Encode to latent space z_0
		latents = self.vae.encode(image_tensor).latent_dist.sample(generator)
		latents = latents * self.vae.config.scaling_factor
		
		# Encode prompt
		do_cfg = guidance_scale > 1.0
		prompt_embeds, negative_prompt_embeds = self.encode_prompt(
			prompt=prompt,
			device=device,
			num_images_per_prompt=1,
			do_classifier_free_guidance=do_cfg,
			negative_prompt=negative_prompt,
		)
		
		if do_cfg:
			prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
		
		# Create DDIMInverseScheduler from current scheduler config
		inverse_scheduler = DDIMInverseScheduler.from_config(self.scheduler.config)
		inverse_scheduler.set_timesteps(num_inference_steps, device=device)
		
		# DDIM Inversion loop: z_0 -> z_T (adding noise progressively)
		# Timesteps go from small t to large T (opposite of denoising)
		for t in tqdm(inverse_scheduler.timesteps, desc="DDIM Inversion"):
			# Expand latents for CFG
			if do_cfg:
				latent_model_input = torch.cat([latents] * 2)
			else:
				latent_model_input = latents
			
			latent_model_input = inverse_scheduler.scale_model_input(latent_model_input, t)
			
			# Predict noise
			noise_pred = self.unet(
				latent_model_input,
				t,
				encoder_hidden_states=prompt_embeds,
				return_dict=False,
			)[0]
			
			# Apply CFG
			if do_cfg:
				noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
				noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
			
			# DDIM inverse step: z_t -> z_{t+1} (adding noise)
			latents = inverse_scheduler.step(noise_pred, t, latents, return_dict=False)[0]
		
		return latents


	# ----------------------------------------------------------------------------------------------------
	# Partial Denoising - Denoise for only N steps
	# ----------------------------------------------------------------------------------------------------

	@torch.no_grad()
	def partial_denoise(
		self,
		latents: torch.Tensor,
		prompt: str = "",
		negative_prompt: str = "",
		num_inference_steps: int = 50,
		guidance_scale: float = 7.5,
		num_steps_forward: int = 10,
		generator: any = None,
	):
		"""
		Partial denoising - run only N forward denoising steps.
		
		Args:
			latents: Starting latent X_T
			prompt: Conditioning prompt for denoising
			negative_prompt: Negative prompt for denoising
			num_inference_steps: Total number of steps (determines timestep spacing)
			guidance_scale: Guidance scale for denoising
			num_steps_forward: Number of steps to denoise (not full generation)
			generator: Random generator for reproducibility
		
		Returns:
			Partially denoised latent (at timestep T - num_steps_forward)
		"""
		device = self._execution_device
		
		# Encode prompt
		do_cfg = guidance_scale > 1.0
		prompt_embeds, negative_prompt_embeds = self.encode_prompt(
			prompt=prompt,
			device=device,
			num_images_per_prompt=1,
			do_classifier_free_guidance=do_cfg,
			negative_prompt=negative_prompt,
		)
		
		if do_cfg:
			prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
		
		# Setup scheduler
		self.scheduler.set_timesteps(num_inference_steps, device=device)
		timesteps = self.scheduler.timesteps
		
		# Only take the first num_steps_forward timesteps
		timesteps = timesteps[:num_steps_forward]
		
		# Denoising loop (partial)
		for t in tqdm(timesteps, desc=f"Partial Denoise ({num_steps_forward} steps)"):
			# Expand latents for CFG
			if do_cfg:
				latent_model_input = torch.cat([latents] * 2)
			else:
				latent_model_input = latents
			
			latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
			
			# Predict noise
			noise_pred = self.unet(
				latent_model_input,
				t,
				encoder_hidden_states=prompt_embeds,
				return_dict=False,
			)[0]
			
			# Apply CFG
			if do_cfg:
				noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
				noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
			
			# DDIM step: z_t -> z_{t-1}
			latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
		
		return latents


	# ----------------------------------------------------------------------------------------------------
	# DDIM Inversion from Latent (starting from intermediate timestep)
	# ----------------------------------------------------------------------------------------------------

	@torch.no_grad()
	def ddim_inversion_from_latent(
		self,
		latents: torch.Tensor,
		prompt: str = "",
		negative_prompt: str = "",
		num_inference_steps: int = 50,
		guidance_scale: float = 1.0,
		start_step: int = 0,
		generator: any = None,
	):
		"""
		DDIM Inversion starting from a latent at an intermediate timestep.
		
		This is used after partial denoising to invert back to X_T.
		The latent is at the state after `start_step` forward denoising steps.
		We need to invert it back through those same timesteps.
		
		Args:
			latents: Latent tensor at intermediate timestep (after start_step forward steps)
			prompt: Conditioning prompt for inversion
			negative_prompt: Negative prompt for inversion
			num_inference_steps: Total number of steps
			guidance_scale: Guidance scale for inversion
			start_step: How many forward denoising steps were taken (we invert these back)
			generator: Random generator for reproducibility
		
		Returns:
			Inverted noise latent z_T
		"""
		device = self._execution_device
		
		# Encode prompt
		do_cfg = guidance_scale > 1.0
		prompt_embeds, negative_prompt_embeds = self.encode_prompt(
			prompt=prompt,
			device=device,
			num_images_per_prompt=1,
			do_classifier_free_guidance=do_cfg,
			negative_prompt=negative_prompt,
		)
		
		if do_cfg:
			prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
		
		# Create DDIMInverseScheduler
		inverse_scheduler = DDIMInverseScheduler.from_config(self.scheduler.config)
		inverse_scheduler.set_timesteps(num_inference_steps, device=device)
		
		# Get the forward timesteps to understand where we are
		self.scheduler.set_timesteps(num_inference_steps, device=device)
		forward_timesteps = self.scheduler.timesteps
		
		# After start_step forward denoising steps, we are at forward_timesteps[start_step-1] 
		# (or at X_T if start_step=0)
		# We need to invert back through the first start_step timesteps (in reverse order)
		# 
		# Forward went: T[0] -> T[1] -> ... -> T[start_step-1] (high to low timesteps)
		# Inversion should go: T[start_step-1] -> T[start_step-2] -> ... -> T[0] -> X_T
		#
		# The inverse scheduler timesteps go from low to high (0 -> T)
		# We need to find the inverse timesteps that correspond to the forward timesteps we used
		
		# Get only the timesteps we need to invert through
		# Forward used: forward_timesteps[:start_step] = [981, 961, ..., 801] for 10 steps
		# We need to go back through these in reverse
		timesteps_to_invert = forward_timesteps[:start_step].flip(0)  # [801, 821, ..., 981]
		
		# DDIM Inversion loop - go back through the partial steps
		for t in tqdm(timesteps_to_invert, desc=f"DDIM Inversion (back {start_step} steps)"):
			# Expand latents for CFG
			if do_cfg:
				latent_model_input = torch.cat([latents] * 2)
			else:
				latent_model_input = latents
			
			latent_model_input = inverse_scheduler.scale_model_input(latent_model_input, t)
			
			# Predict noise
			noise_pred = self.unet(
				latent_model_input,
				t,
				encoder_hidden_states=prompt_embeds,
				return_dict=False,
			)[0]
			
			# Apply CFG
			if do_cfg:
				noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
				noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
			
			# DDIM inverse step: z_t -> z_{t+1}
			latents = inverse_scheduler.step(noise_pred, t, latents, return_dict=False)[0]
		
		return latents


	# ----------------------------------------------------------------------------------------------------
	# Pipeline Call
	# ----------------------------------------------------------------------------------------------------

	@torch.no_grad()
	def __call__(
		self,

		# Prompt Arguments
		prompt: Union[str, List[str]] = None,
		negative_prompt: Optional[Union[str, List[str]]] = None,

		# Guidance Arguments
		num_inference_steps: int = 50,
		guidance_method: str = "CFG",
		guidance_params: dict = None,

		# Misc Arguments
		height: Optional[int] = None,
		width: Optional[int] = None,
		timesteps: List[int] = None,
		sigmas: List[float] = None,
		guidance_scale: float = 7.5,
		num_images_per_prompt: Optional[int] = 1,
		eta: float = 0.0,
		generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
		latents: Optional[torch.Tensor] = None,
		prompt_embeds: Optional[torch.Tensor] = None,
		negative_prompt_embeds: Optional[torch.Tensor] = None,
		ip_adapter_image: Optional[PipelineImageInput] = None,
		ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
		output_type: Optional[str] = "pil",
		return_dict: bool = True,
		cross_attention_kwargs: Optional[Dict[str, Any]] = None,
		guidance_rescale: float = 0.0,
		clip_skip: Optional[int] = None,
		callback_on_step_end: Optional[
			Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
		] = None,
		callback_on_step_end_tensor_inputs: List[str] = ["latents"],
		**kwargs,
	):
		r"""
		Function invoked when calling the pipeline for generation.

		Args:
			prompt (`str` or `List[str]`, *optional*):
				The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
			negative_prompt (`str` or `List[str]`, *optional*):
				The prompt or prompts not to guide the image generation. If not defined, one has to pass
				`negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is less than `1`).
			num_inference_steps (`int`, *optional*, defaults to 50):
				The number of denoising steps. More denoising steps usually lead to a higher quality image at the expense of slower inference.
			guidance_method (`str`, *optional*, defaults to `"CFG"`):
				The guidance method to use. Options: "NoGuidance", "CFG".
			guidance_params (`dict`, *optional*):
				The parameters for the guidance method. Different guidance methods require different parameters.
			height (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
				The height in pixels of the generated image. This is set to 512 by default for SD 1.5.
			width (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
				The width in pixels of the generated image. This is set to 512 by default for SD 1.5.
			timesteps (`List[int]`, *optional*):
				Custom timesteps to use for the denoising process.
			sigmas (`List[float]`, *optional*):
				Custom sigmas to use for the denoising process.
			guidance_scale (`float`, *optional*, defaults to 7.5):
				Guidance scale as defined in Classifier-Free Diffusion Guidance.
			num_images_per_prompt (`int`, *optional*, defaults to 1):
				The number of images to generate per prompt.
			eta (`float`, *optional*, defaults to 0.0):
				Corresponds to parameter eta (η) in the DDIM paper.
			generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
				One or a list of torch generator(s) to make generation deterministic.
			latents (`torch.Tensor`, *optional*):
				Pre-generated noisy latents, sampled from a Gaussian distribution.
			prompt_embeds (`torch.Tensor`, *optional*):
				Pre-generated text embeddings.
			negative_prompt_embeds (`torch.Tensor`, *optional*):
				Pre-generated negative text embeddings.
			ip_adapter_image (`PipelineImageInput`, *optional*):
				Optional image input to work with IP Adapters.
			ip_adapter_image_embeds (`List[torch.Tensor]`, *optional*):
				Pre-generated image embeddings for IP-Adapter.
			output_type (`str`, *optional*, defaults to `"pil"`):
				The output format of the generated image.
			return_dict (`bool`, *optional*, defaults to `True`):
				Whether or not to return a StableDiffusionPipelineOutput.
			cross_attention_kwargs (`dict`, *optional*):
				A kwargs dictionary passed to the AttentionProcessor.
			guidance_rescale (`float`, *optional*, defaults to 0.0):
				Guidance rescale factor.
			clip_skip (`int`, *optional*):
				Number of layers to be skipped from CLIP.
			callback_on_step_end (`Callable`, *optional*):
				A function called at the end of each denoising step.
			callback_on_step_end_tensor_inputs (`List`, *optional*):
				The list of tensor inputs for the callback_on_step_end function.

		Returns:
			Tuple containing:
				- image: Generated image(s)
				- intermediate_images: Dictionary of intermediate decoded images at each timestep
				- intermediate_latents: Dictionary of intermediate latents at each timestep
		"""
		# ----------------------------------------------------------------------------------------------------

		guidance_params = guidance_params or {}

		# ----------------------------------------------------------------------------------------------------

		# Basics
		callback = kwargs.pop("callback", None)
		callback_steps = kwargs.pop("callback_steps", None)

		if callback is not None:
			deprecate(
				"callback",
				"1.0.0",
				"Passing `callback` as an input argument to `__call__` is deprecated, consider use `callback_on_step_end`",
			)
		if callback_steps is not None:
			deprecate(
				"callback_steps",
				"1.0.0",
				"Passing `callback_steps` as an input argument to `__call__` is deprecated, consider use `callback_on_step_end`",
			)

		if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
			callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

		# 0. Default height and width to unet
		if not height or not width:
			height = (
				self.unet.config.sample_size
				if self._is_unet_config_sample_size_int
				else self.unet.config.sample_size[0]
			)
			width = (
				self.unet.config.sample_size
				if self._is_unet_config_sample_size_int
				else self.unet.config.sample_size[1]
			)
			height, width = height * self.vae_scale_factor, width * self.vae_scale_factor

		# 1. Check inputs. Raise error if not correct
		self.check_inputs(
			prompt,
			height,
			width,
			callback_steps,
			negative_prompt,
			prompt_embeds,
			negative_prompt_embeds,
			ip_adapter_image,
			ip_adapter_image_embeds,
			callback_on_step_end_tensor_inputs,
		)

		self._guidance_scale = guidance_scale
		self._guidance_rescale = guidance_rescale
		self._clip_skip = clip_skip
		self._cross_attention_kwargs = cross_attention_kwargs
		self._interrupt = False

		# 2. Define call parameters
		if prompt is not None and isinstance(prompt, str):
			batch_size = 1
		elif prompt is not None and isinstance(prompt, list):
			batch_size = len(prompt)
		else:
			batch_size = prompt_embeds.shape[0]

		device = self._execution_device

		# ----------------------------------------------------------------------------------------------------

		# 3. Encode input prompt
		lora_scale = (
			self.cross_attention_kwargs.get("scale", None) if self.cross_attention_kwargs is not None else None
		)

		prompt_embeds, negative_prompt_embeds = self.encode_prompt(
			prompt,
			device,
			num_images_per_prompt,
			self.do_classifier_free_guidance,
			negative_prompt,
			prompt_embeds=prompt_embeds,
			negative_prompt_embeds=negative_prompt_embeds,
			lora_scale=lora_scale,
			clip_skip=self.clip_skip,
		)

		# ----------------------------------------------------------------------------------------------------

		# 4. Prepare timesteps
		timesteps, num_inference_steps = retrieve_timesteps(
			self.scheduler, num_inference_steps, device, timesteps, sigmas
		)

		# 5. Prepare latent variables
		num_channels_latents = self.unet.config.in_channels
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

		# ----------------------------------------------------------------------------------------------------

		# 6. Prepare extra step kwargs
		extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

		# 6.1 Add image embeds for IP-Adapter
		added_cond_kwargs = None
		if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
			image_embeds = self.prepare_ip_adapter_image_embeds(
				ip_adapter_image,
				ip_adapter_image_embeds,
				device,
				batch_size * num_images_per_prompt,
				self.do_classifier_free_guidance,
			)
			added_cond_kwargs = {"image_embeds": image_embeds}

		# ----------------------------------------------------------------------------------------------------

		# 7. Prepare embeddings for CFG
		if self.do_classifier_free_guidance:
			prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)

		prompt_embeds = prompt_embeds.to(device)

		# ----------------------------------------------------------------------------------------------------

		# 8. Optionally get Guidance Scale Embedding
		timestep_cond = None
		if self.unet.config.time_cond_proj_dim is not None:
			guidance_scale_tensor = torch.tensor(self.guidance_scale - 1).repeat(batch_size * num_images_per_prompt)
			timestep_cond = self.get_guidance_scale_embedding(
				guidance_scale_tensor, embedding_dim=self.unet.config.time_cond_proj_dim
			).to(device=device, dtype=latents.dtype)

		# ----------------------------------------------------------------------------------------------------

		# 9. Store intermediate latents
		intermediate_latents = {}

		# 9.5. Assertions
		if guidance_method == "NoGuidance":
			assert self.do_classifier_free_guidance == False, "No Guidance cannot be used with True Classifier-Free Guidance. Please set guidance_scale from kwargs to 1.0 or less."
		# Note: CFG method handles both guided (scale > 1.0) and unguided (scale <= 1.0) cases

		# ----------------------------------------------------------------------------------------------------

		# 10. Denoising loop
		num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
		self._num_timesteps = len(timesteps)

		with self.progress_bar(total=num_inference_steps) as progress_bar:
			for i, t in enumerate(timesteps):
				if self.interrupt:
					continue

				# Default Arguments for the Denoising Step
				default_arguments = {
					"latents": latents,
					"t": t,
					"prompt_embeds": prompt_embeds,
					"timestep_cond": timestep_cond,
					"added_cond_kwargs": added_cond_kwargs,
					"extra_step_kwargs": extra_step_kwargs,
				}

				# Denoising and guidance method
				if guidance_method == "NoGuidance" or guidance_method == "CFG":
					latents = self.CFG(
						# Default Arguments
						**default_arguments,

						# Guidance Arguments
						guidance_scale=guidance_params.get("guidance_scale", guidance_scale),
					)
				else:
					raise ValueError(f"Guidance method {guidance_method} not recognized. Available: 'NoGuidance', 'CFG'")

				# Store intermediate latents
				intermediate_latents[t.item()] = latents

				if callback_on_step_end is not None:
					callback_kwargs = {}
					for k in callback_on_step_end_tensor_inputs:
						callback_kwargs[k] = locals()[k]
					callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

					latents = callback_outputs.pop("latents", latents)
					prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

				# call the callback, if provided
				if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
					progress_bar.update()
					if callback is not None and i % callback_steps == 0:
						step_idx = i // getattr(self.scheduler, "order", 1)
						callback(step_idx, t, latents)

		# ----------------------------------------------------------------------------------------------------

		# 11. Scale and decode the image latents with vae
		if not output_type == "latent":
			image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False, generator=generator)[0]
			image, has_nsfw_concept = self.run_safety_checker(image, device, prompt_embeds.dtype)
		else:
			image = latents
			has_nsfw_concept = None

		# ----------------------------------------------------------------------------------------------------

		# 11.5. Scale and decode the intermediate latents with vae
		intermediate_images = {}
		if not output_type == "latent":
			for step, step_latents in intermediate_latents.items():
				step_latents = step_latents.to(self.vae.device)
				clean_image = self.vae.decode(step_latents / self.vae.config.scaling_factor, return_dict=False)[0]
				intermediate_images[step] = clean_image.to("cpu")

		# ----------------------------------------------------------------------------------------------------

		# 12. Post-process the image
		if not output_type == "latent":
			if has_nsfw_concept is None:
				do_denormalize = [True] * image.shape[0]
			else:
				do_denormalize = [not has_nsfw for has_nsfw in has_nsfw_concept]
			image = self.image_processor.postprocess(image, output_type=output_type, do_denormalize=do_denormalize)

		# ----------------------------------------------------------------------------------------------------

		# 12.5. Post-process the intermediate images
		if not output_type == "latent":
			for step, clean_image in intermediate_images.items():
				clean_image = self.image_processor.postprocess(clean_image, output_type=output_type)
				intermediate_images[step] = clean_image

		# ----------------------------------------------------------------------------------------------------

		# Offload all models
		self.maybe_free_model_hooks()

		return (image, intermediate_images, intermediate_latents)
