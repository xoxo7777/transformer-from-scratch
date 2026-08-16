"""
LayerNorm implemented from scratch (no nn.LayerNorm).

Uses learnable affine parameters gamma (scale) and beta (shift),
normalising over the last dimension of the input tensor.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """
    Layer normalisation over the last dimension.

    Formula:
        y = gamma * (x - mean) / (std + eps) + beta

    Parameters
    ----------
    d_model : int
        Size of the last dimension (feature dimension).
    eps : float
        Small value added to the denominator for numerical stability.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (..., d_model).

        Returns
        -------
        torch.Tensor
            Same shape as input, normalised and affine-transformed.
        """
        mean = x.mean(dim=-1, keepdim=True)           # (..., 1)
        # Using unbiased=False (population std) is standard for LayerNorm
        std = x.std(dim=-1, keepdim=True, unbiased=False)  # (..., 1)
        x_norm = (x - mean) / (std + self.eps)
        return self.gamma * x_norm + self.beta

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, eps={self.eps}"
