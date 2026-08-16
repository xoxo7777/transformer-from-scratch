"""
Positional Encoding implementations.

Provides two variants:
  1. SinusoidalPositionalEncoding  – fixed, computed from sine/cosine functions.
  2. LearnedPositionalEmbedding    – trainable nn.Embedding lookup table.

Both add positional information to the token embeddings before passing
them to the transformer blocks.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding from "Attention Is All You Need".

    For each position pos and each dimension i:
        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    The encoding is computed once and stored as a non-trainable buffer.

    Parameters
    ----------
    d_model : int
        Embedding dimension.
    max_seq_len : int
        Maximum sequence length to pre-compute.
    dropout : float
        Dropout applied to (embedding + positional encoding).
    """

    def __init__(
        self,
        d_model: int,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Build (max_seq_len, d_model) encoding matrix
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)  # (T, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])

        # Shape: (1, max_seq_len, d_model)  — broadcast over batch dimension
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Token embeddings, shape (batch, seq_len, d_model).

        Returns
        -------
        torch.Tensor
            x + positional encoding, shape (batch, seq_len, d_model).
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]  # type: ignore[index]
        return self.dropout(x)


class LearnedPositionalEmbedding(nn.Module):
    """
    Learnable positional embedding (used in GPT).

    A simple nn.Embedding table of size (max_seq_len, d_model) whose weights
    are jointly optimised with the rest of the model.

    Parameters
    ----------
    d_model : int
        Embedding dimension.
    max_seq_len : int
        Maximum sequence length.
    dropout : float
        Dropout applied after adding positional embeddings.
    """

    def __init__(
        self,
        d_model: int,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.max_seq_len = max_seq_len
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Token embeddings, shape (batch, seq_len, d_model).

        Returns
        -------
        torch.Tensor
            x + learned positional embeddings.
        """
        batch, seq_len, _ = x.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)  # (1, seq_len)
        pos_emb = self.embedding(positions)  # (1, seq_len, d_model)
        return self.dropout(x + pos_emb)

    def extra_repr(self) -> str:
        return f"max_seq_len={self.max_seq_len}, d_model={self.d_model}"
