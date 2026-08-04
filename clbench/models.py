"""Models for the continual-learning benchmark."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Standard 2-hidden-layer MLP used across the CL literature
    (e.g. EWC / GEM papers use 2x[100..400] units on MNIST variants).

    Multi-head: `heads` output layers of `head_dim` units; forward takes
    a task id to select the head. For shared-head protocols use heads=1.
    """

    def __init__(self, in_dim: int = 784, hidden: int = 256,
                 heads: int = 5, head_dim: int = 2, depth: int = 2):
        super().__init__()
        self.depth = depth
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.heads = nn.ModuleList(
            [nn.Linear(hidden, head_dim) for _ in range(heads)])

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)

    def forward(self, x: torch.Tensor, task: int = 0) -> torch.Tensor:
        return self.heads[task](self.body(x))
