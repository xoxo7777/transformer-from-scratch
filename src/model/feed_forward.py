"""
Position-wise Feed-Forward Network.

Two-layer MLP applied independently to each position:
    FFN(x) = W_2 * GELU(W_1 * x + b_1) + b_2

The inner dimension d_ff is typically 4 * d_model (following the original
"Attention Is All You Need" paper).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise two-layer feed-forward network with GELU activation.

    Parameters
    ----------
    d_model : int
        Input and output dimension.
    d_ff : int
        Inner (hidden) dimension.
    dropout : float
        Dropout probability applied after the GELU activation.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        self.d_ff = d_ff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, seq_len, d_model).

        Returns
        -------
        torch.Tensor
            Shape (batch, seq_len, d_model).
        """
        # W_1 x + b_1 -> GELU -> dropout -> W_2 + b_2
        return self.w2(self.dropout(F.gelu(self.w1(x))))

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, d_ff={self.d_ff}"
