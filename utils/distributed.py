"""
References:
- https://github.com/facebookresearch/jepa

Used GPT-4o to generate documentation and comments to the original code.
"""
# Importing Libraries
import torch
import torch.distributed as dist

import os
import subprocess
import builtins
import datetime
from logging import getLogger
logger = getLogger()


def is_dist_avail_and_initialized():
	if not dist.is_available():
		return False
	if not dist.is_initialized():
		return False
	return True


def get_world_size():
	if not is_dist_avail_and_initialized():
		return 1
	return dist.get_world_size()


def get_rank():
	if not is_dist_avail_and_initialized():
		return 0
	return dist.get_rank()


def is_main_process():
	return get_rank() == 0
			

def setup_for_distributed(is_master):
	"""
	This function disables printing when not in master process
	"""
	builtin_print = builtins.print

	def print(*args, **kwargs):
		force = kwargs.pop("force", False)
		force = force or (get_world_size() > 8)
		if is_master or force:
			now = datetime.datetime.now().time()
			builtin_print("[{}] ".format(now), end="")  # print with time stamp
			builtin_print(*args, **kwargs)

	builtins.print = print


def init_distributed(args):
	if 'SLURM_PROCID' in os.environ:
		# SLURM Environment
		args["rank"] = int(os.environ['SLURM_PROCID'])
		args["world_size"] = int(os.environ['SLURM_NTASKS'])
		args["local_rank"] = args["rank"] % torch.cuda.device_count()

		# Set MASTER_ADDR and MASTER_PORT
		node_list = os.environ['SLURM_NODELIST']
		addr = subprocess.getoutput(f'scontrol show hostname {node_list} | head -n1')
		os.environ['MASTER_ADDR'] = addr
		os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '12345')
		args["dist_url"] = f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}"
	elif 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
		args["rank"] = int(os.environ['RANK'])
		args["world_size"] = int(os.environ['WORLD_SIZE'])
		args["local_rank"] = int(os.environ['LOCAL_RANK'])
	else:
		print('Not using distributed mode')
		args["distributed"] = False
		return

	args["distributed"] = True
	torch.cuda.set_device(args["local_rank"])
	args["dist_backend"] = "nccl"
	print(
		"| distributed init (rank {}): {}, local_rank {}".format(
			args["rank"], args["dist_url"], args["local_rank"]
		),
		# flush=True,
	)
	torch.distributed.init_process_group(
		backend=args["dist_backend"],
		init_method=args["dist_url"],
		world_size=args["world_size"],
		rank=args["rank"],
	)
	torch.distributed.barrier()
	setup_for_distributed(args["rank"] == 0)


class AllGather(torch.autograd.Function):
	"""
	Custom autograd function for performing an all-gather operation across all processes.

	Behavior:
		- In the forward pass, gathers tensors from all processes and concatenates them.
		- In the backward pass, reduces the gradients across all processes.

	Methods:
		forward(ctx, x):
			Performs the all-gather operation during the forward pass.

		backward(ctx, grads):
			Reduces the gradients during the backward pass.
	"""

	@staticmethod
	def forward(ctx, x):
		if (
			dist.is_available()
			and dist.is_initialized()
			and (dist.get_world_size() > 1)
		):
			# Ensure the tensor is contiguous in memory
			x = x.contiguous()
			# Create a list to store tensors from all processes
			outputs = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
			# Perform the all-gather operation
			dist.all_gather(outputs, x)
			# Concatenate the gathered tensors along the first dimension
			return torch.cat(outputs, 0)
		return x  # If distributed is not initialized, return the input tensor

	@staticmethod
	def backward(ctx, grads):
		if (
			dist.is_available()
			and dist.is_initialized()
			and (dist.get_world_size() > 1)
		):
			# Compute the slice of gradients for the current process
			s = (grads.shape[0] // dist.get_world_size()) * dist.get_rank()
			e = (grads.shape[0] // dist.get_world_size()) * (dist.get_rank() + 1)
			grads = grads.contiguous()
			# Perform an all-reduce operation to sum gradients across all processes
			dist.all_reduce(grads)
			return grads[s:e]  # Return the slice of gradients for this process
		return grads  # If distributed is not initialized, return the input gradients


class AllReduceSum(torch.autograd.Function):
	"""
	Custom autograd function for performing an all-reduce sum operation across all processes.

	Behavior:
		- In the forward pass, sums the input tensor across all processes.
		- In the backward pass, simply returns the gradients.

	Methods:
		forward(ctx, x):
			Performs the all-reduce sum operation during the forward pass.

		backward(ctx, grads):
			Passes the gradients unchanged during the backward pass.
	"""

	@staticmethod
	def forward(ctx, x):
		if (
			dist.is_available()
			and dist.is_initialized()
			and (dist.get_world_size() > 1)
		):
			# Ensure the tensor is contiguous in memory
			x = x.contiguous()
			# Perform the all-reduce sum operation
			dist.all_reduce(x)
		return x

	@staticmethod
	def backward(ctx, grads):
		return grads  # Gradients are passed unchanged


class AllReduce(torch.autograd.Function):
	"""
	Custom autograd function for performing an all-reduce mean operation across all processes.

	Behavior:
		- In the forward pass, computes the mean of the input tensor across all processes.
		- In the backward pass, simply returns the gradients.

	Methods:
		forward(ctx, x):
			Performs the all-reduce mean operation during the forward pass.

		backward(ctx, grads):
			Passes the gradients unchanged during the backward pass.
	"""

	@staticmethod
	def forward(ctx, x):
		if (
			dist.is_available()
			and dist.is_initialized()
			and (dist.get_world_size() > 1)
		):
			# Ensure the tensor is contiguous in memory and divide by world size
			x = x.contiguous() / dist.get_world_size()
			# Perform the all-reduce operation
			dist.all_reduce(x)
		return x

	@staticmethod
	def backward(ctx, grads):
		return grads  # Gradients are passed unchanged