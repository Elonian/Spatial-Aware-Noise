# Importing Libraries
import torch

import diffusers
try:
    from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
except ImportError:
    MultiPipelineCallbacks = None
    PipelineCallback = None
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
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
from typing import Callable, List, Optional, Tuple, Union, Dict, Any
import copy
from pipelines.src.pipeline_stable_diffusion_xl import StableDiffusionXLPipeline
from pipelines.src.pipeline_stable_diffusion_xl import (
	retrieve_timesteps,
	rescale_noise_cfg
)


class CustomStableDiffusionXLPipeline(StableDiffusionXLPipeline):
	"""
	Custom Stable Diffusion XL Pipeline for Concept Erasure testing.
	
	This pipeline extends the base SDXL pipeline with custom guidance methods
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
		prompt_2: Optional[Union[str, List[str]]] = None,
		height: Optional[int] = None,
		width: Optional[int] = None,
		timesteps: List[int] = None,
		sigmas: List[float] = None,
		denoising_end: Optional[float] = None,
		guidance_scale: float = 5.0,
		negative_prompt_2: Optional[Union[str, List[str]]] = None,
		num_images_per_prompt: Optional[int] = 1,
		eta: float = 0.0,
		generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
		latents: Optional[torch.Tensor] = None,
		prompt_embeds: Optional[torch.Tensor] = None,
		negative_prompt_embeds: Optional[torch.Tensor] = None,
		pooled_prompt_embeds: Optional[torch.Tensor] = None,
		negative_pooled_prompt_embeds: Optional[torch.Tensor] = None,
		ip_adapter_image: Optional[PipelineImageInput] = None,
		ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
		output_type: Optional[str] = "pil",
		return_dict: bool = True,
		cross_attention_kwargs: Optional[Dict[str, Any]] = None,
		guidance_rescale: float = 0.0,
		original_size: Optional[Tuple[int, int]] = None,
		crops_coords_top_left: Tuple[int, int] = (0, 0),
		target_size: Optional[Tuple[int, int]] = None,
		negative_original_size: Optional[Tuple[int, int]] = None,
		negative_crops_coords_top_left: Tuple[int, int] = (0, 0),
		negative_target_size: Optional[Tuple[int, int]] = None,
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
			prompt_2 (`str` or `List[str]`, *optional*):
				The prompt or prompts to be sent to the `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
				used in both text-encoders.
			height (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
				The height in pixels of the generated image. This is set to 1024 by default for the best results.
			width (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
				The width in pixels of the generated image. This is set to 1024 by default for the best results.
			timesteps (`List[int]`, *optional*):
				Custom timesteps to use for the denoising process.
			sigmas (`List[float]`, *optional*):
				Custom sigmas to use for the denoising process.
			denoising_end (`float`, *optional*):
				When specified, determines the fraction (between 0.0 and 1.0) of the total denoising process to be completed.
			guidance_scale (`float`, *optional*, defaults to 5.0):
				Guidance scale as defined in Classifier-Free Diffusion Guidance.
			negative_prompt_2 (`str` or `List[str]`, *optional*):
				The prompt or prompts not to guide the image generation to be sent to `tokenizer_2` and `text_encoder_2`.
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
			pooled_prompt_embeds (`torch.Tensor`, *optional*):
				Pre-generated pooled text embeddings.
			negative_pooled_prompt_embeds (`torch.Tensor`, *optional*):
				Pre-generated negative pooled text embeddings.
			ip_adapter_image (`PipelineImageInput`, *optional*):
				Optional image input to work with IP Adapters.
			ip_adapter_image_embeds (`List[torch.Tensor]`, *optional*):
				Pre-generated image embeddings for IP-Adapter.
			output_type (`str`, *optional*, defaults to `"pil"`):
				The output format of the generated image.
			return_dict (`bool`, *optional*, defaults to `True`):
				Whether or not to return a StableDiffusionXLPipelineOutput.
			cross_attention_kwargs (`dict`, *optional*):
				A kwargs dictionary passed to the AttentionProcessor.
			guidance_rescale (`float`, *optional*, defaults to 0.0):
				Guidance rescale factor.
			original_size (`Tuple[int]`, *optional*, defaults to (1024, 1024)):
				Part of SDXL's micro-conditioning.
			crops_coords_top_left (`Tuple[int]`, *optional*, defaults to (0, 0)):
				Part of SDXL's micro-conditioning.
			target_size (`Tuple[int]`, *optional*, defaults to (1024, 1024)):
				Part of SDXL's micro-conditioning.
			negative_original_size (`Tuple[int]`, *optional*):
				Part of SDXL's micro-conditioning.
			negative_crops_coords_top_left (`Tuple[int]`, *optional*, defaults to (0, 0)):
				Part of SDXL's micro-conditioning.
			negative_target_size (`Tuple[int]`, *optional*):
				Part of SDXL's micro-conditioning.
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
		height = height or self.default_sample_size * self.vae_scale_factor
		width = width or self.default_sample_size * self.vae_scale_factor

		original_size = original_size or (height, width)
		target_size = target_size or (height, width)

		# 1. Check inputs. Raise error if not correct
		self.check_inputs(
			prompt,
			prompt_2,
			height,
			width,
			callback_steps,
			negative_prompt,
			negative_prompt_2,
			prompt_embeds,
			negative_prompt_embeds,
			pooled_prompt_embeds,
			negative_pooled_prompt_embeds,
			ip_adapter_image,
			ip_adapter_image_embeds,
			callback_on_step_end_tensor_inputs,
		)

		self._guidance_scale = guidance_scale
		self._guidance_rescale = guidance_rescale
		self._clip_skip = clip_skip
		self._cross_attention_kwargs = cross_attention_kwargs
		self._denoising_end = denoising_end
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

		(
			prompt_embeds,
			negative_prompt_embeds,
			pooled_prompt_embeds,
			negative_pooled_prompt_embeds,
		) = self.encode_prompt(
			prompt=prompt,
			prompt_2=prompt_2,
			device=device,
			num_images_per_prompt=num_images_per_prompt,
			do_classifier_free_guidance=self.do_classifier_free_guidance,
			negative_prompt=negative_prompt,
			negative_prompt_2=negative_prompt_2,
			prompt_embeds=prompt_embeds,
			negative_prompt_embeds=negative_prompt_embeds,
			pooled_prompt_embeds=pooled_prompt_embeds,
			negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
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

		# 6. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
		extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

		# 7. Prepare added time ids & embeddings
		add_text_embeds = pooled_prompt_embeds
		if self.text_encoder_2 is None:
			text_encoder_projection_dim = int(pooled_prompt_embeds.shape[-1])
		else:
			text_encoder_projection_dim = self.text_encoder_2.config.projection_dim

		add_time_ids = self._get_add_time_ids(
			original_size,
			crops_coords_top_left,
			target_size,
			dtype=prompt_embeds.dtype,
			text_encoder_projection_dim=text_encoder_projection_dim,
		)
		if negative_original_size is not None and negative_target_size is not None:
			negative_add_time_ids = self._get_add_time_ids(
				negative_original_size,
				negative_crops_coords_top_left,
				negative_target_size,
				dtype=prompt_embeds.dtype,
				text_encoder_projection_dim=text_encoder_projection_dim,
			)
		else:
			negative_add_time_ids = add_time_ids

		# --------------------------------------------------

		# 7.25. Prepare embeddings for CFG
		if self.do_classifier_free_guidance:
			prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
			add_text_embeds = torch.cat([negative_pooled_prompt_embeds, add_text_embeds], dim=0)
			add_time_ids = torch.cat([negative_add_time_ids, add_time_ids], dim=0)

		# --------------------------------------------------

		prompt_embeds = prompt_embeds.to(device)
		add_text_embeds = add_text_embeds.to(device)
		add_time_ids = add_time_ids.to(device).repeat(batch_size * num_images_per_prompt, 1)

		if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
			image_embeds = self.prepare_ip_adapter_image_embeds(
				ip_adapter_image,
				ip_adapter_image_embeds,
				device,
				batch_size * num_images_per_prompt,
				self.do_classifier_free_guidance,
			)

		# ----------------------------------------------------------------------------------------------------

		# 8. Denoising loop
		num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)

		# 8.1 Apply denoising_end
		if (
			self.denoising_end is not None
			and isinstance(self.denoising_end, float)
			and self.denoising_end > 0
			and self.denoising_end < 1
		):
			discrete_timestep_cutoff = int(
				round(
					self.scheduler.config.num_train_timesteps
					- (self.denoising_end * self.scheduler.config.num_train_timesteps)
				)
			)
			num_inference_steps = len(list(filter(lambda ts: ts >= discrete_timestep_cutoff, timesteps)))
			timesteps = timesteps[:num_inference_steps]

		# 9. Optionally get Guidance Scale Embedding
		timestep_cond = None
		if self.unet.config.time_cond_proj_dim is not None:
			guidance_scale_tensor = torch.tensor(self.guidance_scale - 1).repeat(batch_size * num_images_per_prompt)
			timestep_cond = self.get_guidance_scale_embedding(
				guidance_scale_tensor, embedding_dim=self.unet.config.time_cond_proj_dim
			).to(device=device, dtype=latents.dtype)

		# ----------------------------------------------------------------------------------------------------

		# 9.5. Store intermediate latents
		intermediate_latents = {}

		# 9.75. Common Settings for the Denoising Loop
		added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
		if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
			added_cond_kwargs["image_embeds"] = image_embeds

		# 9.9. Assertions
		if guidance_method == "NoGuidance":
			assert self.do_classifier_free_guidance == False, "No Guidance cannot be used with True Classifier-Free Guidance. Please set guidance_scale from kwargs to 1.0 or less."
		else:
			assert self.do_classifier_free_guidance == True, f"{guidance_method} requires Classifier-Free Guidance. Please set guidance_scale from kwargs to greater than 1.0."

		# ----------------------------------------------------------------------------------------------------

		# 10. Denoising loop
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
					add_text_embeds = callback_outputs.pop("add_text_embeds", add_text_embeds)
					add_time_ids = callback_outputs.pop("add_time_ids", add_time_ids)

				# call the callback, if provided
				if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
					progress_bar.update()
					if callback is not None and i % callback_steps == 0:
						step_idx = i // getattr(self.scheduler, "order", 1)
						callback(step_idx, t, latents)

		# ----------------------------------------------------------------------------------------------------

		# 11. Scale and decode the image latents with vae
		if not output_type == "latent":
			# make sure the VAE is in float32 mode, as it overflows in float16
			needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast

			if needs_upcasting:
				# Convert entire VAE to float32 (don't use self.upcast_vae() as it partially reverts)
				self.vae.to(dtype=torch.float32)
				latents = latents.to(torch.float32)
			elif latents.dtype != self.vae.dtype:
				if torch.backends.mps.is_available():
					# some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
					self.vae = self.vae.to(latents.dtype)

			# unscale/denormalize the latents
			# denormalize with the mean and std if available and not None
			has_latents_mean = hasattr(self.vae.config, "latents_mean") and self.vae.config.latents_mean is not None
			has_latents_std = hasattr(self.vae.config, "latents_std") and self.vae.config.latents_std is not None
			if has_latents_mean and has_latents_std:
				latents_mean = (
					torch.tensor(self.vae.config.latents_mean).view(1, 4, 1, 1).to(latents.device, latents.dtype)
				)
				latents_std = (
					torch.tensor(self.vae.config.latents_std).view(1, 4, 1, 1).to(latents.device, latents.dtype)
				)
				latents = latents * latents_std / self.vae.config.scaling_factor + latents_mean
			else:
				latents = latents / self.vae.config.scaling_factor

			image = self.vae.decode(latents, return_dict=False)[0]

			# cast back to fp16 if needed
			if needs_upcasting:
				self.vae.to(dtype=torch.float16)
		else:
			image = latents

		# ----------------------------------------------------------------------------------------------------

		# 11.5. Scale and decode the intermediate latents with vae
		intermediate_images = {}
		if not output_type == "latent":
			# make sure the VAE is in float32 mode, as it overflows in float16
			needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast

			if needs_upcasting:
				# Convert entire VAE to float32 (don't use self.upcast_vae() as it partially reverts)
				self.vae.to(dtype=torch.float32)

			for step, step_latents in intermediate_latents.items():
				step_latents = step_latents.to(self.vae.device).to(torch.float32)

				# unscale/denormalize the latents
				# denormalize with the mean and std if available and not None
				if has_latents_mean and has_latents_std:
					step_latents = step_latents * latents_std / self.vae.config.scaling_factor + latents_mean
				else:
					step_latents = step_latents / self.vae.config.scaling_factor

				clean_image = self.vae.decode(step_latents, return_dict=False)[0]

				intermediate_images[step] = clean_image.to("cpu")

			# cast back to fp16 if needed
			if needs_upcasting:
				self.vae.to(dtype=torch.float16)

		# ----------------------------------------------------------------------------------------------------

		# 12. Post-process the image
		if not output_type == "latent":
			# apply watermark if available
			if self.watermark is not None:
				image = self.watermark.apply_watermark(image)

			image = self.image_processor.postprocess(image, output_type=output_type)

		# ----------------------------------------------------------------------------------------------------

		# 12.5. Post-process the intermediate images
		if not output_type == "latent":
			for step, clean_image in intermediate_images.items():
				# apply watermark if available
				if self.watermark is not None:
					clean_image = self.watermark.apply_watermark(clean_image)

				clean_image = self.image_processor.postprocess(clean_image, output_type=output_type)

				intermediate_images[step] = clean_image

		# ----------------------------------------------------------------------------------------------------

		# Offload all models
		self.maybe_free_model_hooks()

		return (image, intermediate_images, intermediate_latents)
