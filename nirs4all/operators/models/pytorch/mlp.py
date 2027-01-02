"""A small PyTorch network that takes spectra of any width."""
from __future__ import annotations

import math
from typing import Any

from nirs4all.utils.backend import framework


@framework("pytorch")
def structural_mlp(input_shape: tuple[int, ...], hidden_units: int = 8) -> Any:
    """Build a network with one hidden layer and one output, for a regression.

    Args:
        input_shape: The shape of one row. All its values are inputs of the first layer.
        hidden_units: The size of the hidden layer, from 1 to 128.
    """
    import torch

    if type(hidden_units) is not int or not 1 <= hidden_units <= 128:
        raise ValueError("structural_mlp: `hidden_units` must be a whole number from 1 to 128")
    width = math.prod(input_shape)
    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(width, hidden_units), torch.nn.ReLU(), torch.nn.Linear(hidden_units, 1))
