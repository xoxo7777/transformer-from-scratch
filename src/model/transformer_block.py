"""
Transformer Block using pre-norm residual connections.

Architecture (Pre-LN, as in GPT-2):
    x -> LayerNorm -> MultiHeadAttention -> residual
    x -> LayerNorm -> FeedForward         -> residual

Pre-norm (normalise before sub-layer) is preferred over post-norm for
stable training of deep networks without learning-rate warmup tricks.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feed_forward import PositionwiseFeedForward
from .layer_norm import LayerNorm


class TransformerBlock(nn.Module):
    """
    Single decoder-only transformer block with pre-norm residuals.

    Parameters
    ----------
    d_model : int
        Embedding dimension.
    n_heads : int
        Number of attention heads.
    d_ff : int
        Feed-forward inner dimension.
    dropout : float
        Dropout applied inside attention and FFN.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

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
            Causal mask, shape (1, 1, seq_len, seq_len).

        Returns
        -------
        torch.Tensor
            Shape (batch, seq_len, d_model).
        """
        # Pre-norm attention sub-layer with residual
        x = x + self.dropout(self.attn(self.ln1(x), mask=mask))

        # Pre-norm feed-forward sub-layer with residual
        x = x + self.dropout(self.ffn(self.ln2(x)))

        return x
