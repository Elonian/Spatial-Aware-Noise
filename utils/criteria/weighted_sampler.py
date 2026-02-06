"""
References:
- https://github.com/facebookresearch/jepa

Used GPT-4o to generate documentation and comments to the original code.
"""

# Importing Libraries
import numpy as np

import torch
from torch.utils.data import (
	Dataset,
	Sampler,
	DistributedSampler,
	WeightedRandomSampler
)

from typing import Iterator, Optional
from operator import itemgetter


# Dataset Sampler Wrapper
class DatasetFromSampler(Dataset):
	def __init__(self,
		sampler: Sampler
	):
		"""
		A wrapper for a Pytorch Sampler to be used as a Dataset.

		Args:
			sampler (Sampler): A Pytorch Sampler object.
		"""
		self.sampler = sampler
		self.sampler_list = None

	def __getitem__(self, index: int):
		if self.sampler_list is None:
			self.sampler_list = list(self.sampler)

		return self.sampler_list[index]

	def __len__(self) -> int:
		return len(self.sampler)


# Distributed Sampler Wrapper
class DistributedSamplerWrapper(DistributedSampler):
	def __init__(
		self,
		sampler,
		num_replicas: Optional[int] = None,
		rank: Optional[int] = None,
		shuffle: bool = True,
	):
		"""
		A wrapper for a DistributedSampler.

		Args:
			sampler (Sampler): A Pytorch Sampler object.
			num_replicas (int, optional): Number of processes participating in distributed training.
			rank (int, optional): Rank of the current process within num_replicas.
			shuffle (bool, optional): Whether to shuffle the data at every epoch.
		"""
		super(DistributedSamplerWrapper, self).__init__(
			DatasetFromSampler(sampler),
			num_replicas=num_replicas,
			rank=rank,
			shuffle=shuffle,
		)
		self.sampler = sampler

	def __iter__(self) -> Iterator[int]:
		self.dataset = DatasetFromSampler(self.sampler)
		indexes_of_indexes = super().__iter__()
		subsampler_indexes = self.dataset

		return iter(itemgetter(*indexes_of_indexes)(subsampler_indexes))


# Custom Weighted Random Sampler
class CustomWeightedRandomSampler(WeightedRandomSampler):
	def __init__(self, *args, **kwargs):
		"""
		Generalized WeightedRandomSampler to allow for more than 2^24 samples

		Args:
			*args: Positional arguments for WeightedRandomSampler.
			**kwargs: Keyword arguments for WeightedRandomSampler.
		"""
		super().__init__(*args, **kwargs)

	def __iter__(self):
		rand_tensor = np.random.choice(
			range(0, len(self.weights)),
			size=self.num_samples,
			p=self.weights.numpy() / torch.sum(self.weights).numpy(),
			replace=self.replacement
		)
		rand_tensor = torch.from_numpy(rand_tensor)

		return iter(rand_tensor.tolist())


# Distributed Weighted Sampler
class DistributedWeightedSampler(DistributedSamplerWrapper):
	def __init__(
		self,
		weights,
		num_replicas: Optional[int] = None,
		rank: Optional[int] = None,
		shuffle: bool = True,
	):
		"""
		A wrapper for a DistributedWeightedSampler.

		Args:
			weights (Tensor): A tensor of weights for each sample.
			num_replicas (int, optional): Number of processes participating in distributed training.
			rank (int, optional): Rank of the current process within num_replicas.
			shuffle (bool, optional): Whether to shuffle the data at every epoch.
		"""
		weighted_sampler = CustomWeightedRandomSampler(
			weights=weights,
			num_samples=len(weights),
			replacement=False)

		super(DistributedWeightedSampler, self).__init__(
			sampler=weighted_sampler,
			num_replicas=num_replicas,
			rank=rank,
			shuffle=shuffle,
		)
