# Importing Libraries
import numpy as np

import torch
import torchvision.transforms as transforms

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))
import pickle

def get_seed_generator(seed:int):
	if seed >= 0:
		generator = torch.Generator().manual_seed(seed)
	else:
		assert False, "Seed must be a positive integer."

	return generator

def write_logs(
	log_data:dict,
	log_file:str
):
	"""
	Write logs to a specified log file.
	Args:
		log_file (str): Path to the log file.
		log_data (dict): Dictionary containing log data to write.
	"""
	# Write logs to the file
	with open(log_file, 'a') as log_f:
		log_f.write("\n")
		log_f.write("-"*50 + "\n")
		for key, value in log_data.items():
			log_f.write(f"{key}: {value}\n")
		log_f.write("-"*50 + "\n")
		log_f.write("\n")

def save_intermediate_latents(
	intermediate_latents:dict,
	save_path:str,
	flag_save_intermediate_latents:bool=False
):
	"""
	Save the intermediate latents as a .pkl file after converting them to numpy arrays.
	Args:
		intermediate_latents (dict): Dictionary containing the intermediate latents.
		save_path (str): Path to save the .pkl file.
		flag_save_intermediate_latents (bool): Flag to indicate whether to save the intermediate latents.
	"""
	# If flag is False, return
	if not flag_save_intermediate_latents:
		return
	
	# Create Directory
	os.makedirs(os.path.dirname(save_path), exist_ok=True)

	# Convert tensors to numpy arrays
	for key in intermediate_latents.keys():
		intermediate_latents[key] = intermediate_latents[key].cpu().numpy()[0]

	# Save as .pkl file
	with open(save_path, 'wb') as f:
		pickle.dump(intermediate_latents, f)

	print(f"Intermediate latents saved as '{save_path}'")

def save_intermediate_images(
	intermediate_images:dict,
	save_dir:str,
	file_suffix:str=None,
	flag_save_intermediate_images:bool=False
):
	"""
	Save the intermediate images as .png files after converting tensors to PIL images.
	Args:
		intermediate_images (dict): Dictionary containing the intermediate images.
		save_dir (str): Directory to save the images.
		file_suffix (str): Suffix to add to the filenames.
		flag_save_intermediate_images (bool): Flag to indicate whether to save the intermediate images.
	"""
	# If flag is False, return
	if not flag_save_intermediate_images:
		return

	# Create save directory
	os.makedirs(save_dir, exist_ok=True)

	# Convert tensors to PIL images and save as .png files
	for key, image in intermediate_images.items():
		# Convert to PIL image
		# Convert to float32 to avoid PIL issues with bf16 tensors
		image = transforms.ToPILImage()(image.cpu().detach()[0].to(torch.float32))

		# Save as .png file
		key = np.round(key, decimals=3)
		key = str(key).replace('.', 'p')
		if file_suffix is None:
			save_filename = f"t={key}.jpg"
		else:
			save_filename = f"t={key}_{file_suffix}.jpg"
		image.save(os.path.join(save_dir, save_filename), quality=80)
	
	print(f"Intermediate images saved in directory '{save_dir}'")

def save_final_image(
	image:torch.Tensor,
	save_path:str,
	flag_save_final_image:bool=True
):
	"""
	Save the final generated image as a .png file after converting the tensor to a PIL image.
	Args:
		image (torch.Tensor): Final generated image tensor.
		save_path (str): Path to save the image.
		flag_save_final_image (bool): Flag to indicate whether to save the final image.
	"""
	# If flag is False, return
	if not flag_save_final_image:
		return
	
	# Create Directory
	os.makedirs(os.path.dirname(save_path), exist_ok=True)

	# Convert tensor to PIL image and save as .png file
	image = image.cpu().detach()[0].to(torch.float32)
	image = transforms.ToPILImage()(image)
	image.save(save_path)

	print(f"Final generated image saved as '{save_path}'")
