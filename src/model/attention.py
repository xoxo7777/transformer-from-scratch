"""
Multi-Head Self-Attention with optional causal masking and dropout.

Implements scaled dot-product attention:
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

The causal mask ensures that position i can only attend to positions <= i,
which is required for autoregressive language modelling.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention module.

    Parameters
    ----------
    d_model : int
        Model embedding dimension.
    n_heads : int
        Number of attention heads. Must divide d_model evenly.
    dropout : float
        Dropout probability applied to attention weights.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Projections: single linear for Q, K, V (each d_model -> d_model)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        # Output projection
        self.W_o = nn.Linear(d_model, d_model, bias=True)

        self.attn_dropout = nn.Dropout(dropout)

        # Cache for the last attention weights (useful for visualisation)
        self._last_attn_weights: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, seq_len, d_model).
        mask : torch.Tensor | None
            Boolean tensor shape (1, 1, seq_len, seq_len) or
            (batch, 1, seq_len, seq_len).  A value of ``False`` (or 0)
            indicates that position should be masked out (future token).

        Returns
        -------
        torch.Tensor
            Shape (batch, seq_len, d_model).
        """
        batch, seq_len, _ = x.shape

        # 1. Linear projections: (batch, seq_len, d_model)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 2. Reshape to (batch, n_heads, seq_len, d_k)
        Q = Q.view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # 3. Scaled dot-product scores: (batch, n_heads, seq_len, seq_len)
        scale = math.sqrt(self.d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale

        # 4. Apply causal mask (mask==0 => masked position => fill with -inf)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # 5. Softmax over key dimension, then dropout
        attn_weights = F.softmax(scores, dim=-1)       # (batch, n_heads, seq, seq)
        attn_weights = self.attn_dropout(attn_weights)

        # Store for inspection / visualisation
        self._last_attn_weights = attn_weights.detach()

        # 6. Weighted sum of values: (batch, n_heads, seq_len, d_k)
        context = torch.matmul(attn_weights, V)

        # 7. Concatenate heads and project: (batch, seq_len, d_model)
        context = context.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        out = self.W_o(context)
        return out

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create a lower-triangular boolean mask for causal (autoregressive) attention.

        Returns
        -------
        torch.Tensor
            Shape (1, 1, seq_len, seq_len), dtype=torch.bool.
            ``True`` means the position is *allowed* to attend.
        """
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
        return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, n_heads={self.n_heads}, d_k={self.d_k}"
