"""Define the PyTorch model for parameter estimation."""

import numpy as np
import torch
from torch import nn


INPUTS = ("hit_rate", "grouped_rates", "offsets_ms")


def input_tensor(data, key, mask):
    values = data[key][mask]
    if key == "offsets_ms":
        # Trial order carries no information under the independent Gaussian simulator.
        values = np.sort(values, axis=1)
    return torch.as_tensor(values, dtype=torch.float32)


def make_mlp(input_size):
    return nn.Sequential(
        nn.Linear(input_size, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 2),
    )
