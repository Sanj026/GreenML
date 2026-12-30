"""Fixed CPU classifier. Time inference and conversion to lists, excluding setup."""

from functools import lru_cache

import torch
from torch import nn

torch.set_num_threads(1)
model = nn.Linear(8, 3, bias=False).eval()
with torch.no_grad():
    model.weight.copy_(torch.arange(24).reshape(3, 8) / 24)


@lru_cache(maxsize=1)
def inputs(size):
    return (torch.arange(size * 8).reshape(size, 8) % 31) / 31


@torch.inference_mode()
def single(size):
    return [model(row).tolist() for row in inputs(size)]


@torch.inference_mode()
def batched(size):
    return model(inputs(size)).tolist()
