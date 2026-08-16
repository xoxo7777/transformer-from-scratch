"""
GPT-style causal language model built from scratch.

Architecture:
  token embedding (vocab_size, d_model)
  + learned positional embedding (max_seq_len, d_model)
  -> N x TransformerBlock (pre-norm, causal mask)
  -> final LayerNorm
  -> LM head (d_model -> vocab_size), weight-tied to token embedding

The model's forward() returns raw logits.
generate() supports temperature scaling and top-k sampling.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.config import ModelConfig
from .layer_norm import LayerNorm
from .positional_encoding import LearnedPositionalEmbedding
from .transformer_block import TransformerBlock


class GPTModel(nn.Module):
    """
    GPT-style decoder-only transformer language model.

    Parameters
    ----------
    config : ModelConfig
        Architecture hyperparameters.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        # Token embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # Positional embeddings (learned, GPT-style)
        self.pos_embedding = LearnedPositionalEmbedding(
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )

        # Final layer norm (pre-LN models apply one last LN before the head)
        self.ln_final = LayerNorm(config.d_model)

        # Language-model head (no bias; weight-tied to token embedding)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: lm_head and token_embedding share the same matrix
        self.lm_head.weight = self.token_embedding.weight

        # Initialise weights
        self._init_weights()

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """GPT-2 style initialisation."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Scale residual projections by 1/sqrt(2 * n_layers) as in GPT-2
        for block in self.blocks:
            nn.init.normal_(
                block.attn.W_o.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * self.config.n_layers),
            )
            nn.init.normal_(
                block.ffn.w2.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * self.config.n_layers),
            )

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Parameters
        ----------
        idx : torch.Tensor
            Token indices, shape (batch, seq_len).
        targets : torch.Tensor | None
            Target token indices for computing cross-entropy loss,
            shape (batch, seq_len).  If None, only logits are returned.

        Returns
        -------
        logits : torch.Tensor
            Shape (batch, seq_len, vocab_size).
        loss : torch.Tensor | None
            Scalar cross-entropy loss if targets were provided, else None.
        """
        batch, seq_len = idx.shape
        device = idx.device

        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )

        # Token embeddings: (batch, seq_len, d_model)
        tok_emb = self.token_embedding(idx)

        # Add positional embeddings (also applies dropout)
        x = self.pos_embedding(tok_emb)

        # Causal mask: (1, 1, seq_len, seq_len)
        mask = MultiHeadAttention_causal_mask(seq_len, device)

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x, mask=mask)

        # Final layer norm
        x = self.ln_final(x)

        # LM head -> logits
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)

        # Optionally compute loss
        loss: Optional[torch.Tensor] = None
        if targets is not None:
            # Flatten for cross-entropy: (batch * seq_len, vocab_size)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    # ------------------------------------------------------------------
    # Text generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressively generate tokens.

        Parameters
        ----------
        idx : torch.Tensor
            Conditioning token indices, shape (batch, seq_len).
        max_new_tokens : int
            Number of new tokens to generate.
        temperature : float
            Softmax temperature.  Higher = more random; 1.0 = neutral.
        top_k : int | None
            If set, only the top-k logits are considered at each step.

        Returns
        -------
        torch.Tensor
            Shape (batch, seq_len + max_new_tokens) — original + generated tokens.
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to max_seq_len
            idx_cond = idx[:, -self.config.max_seq_len :]

            # Forward pass — only need logits for the last position
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # (batch, vocab_size)

            # Temperature scaling
            logits = logits / temperature

            # Top-k filtering
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                top_values, _ = torch.topk(logits, k)
                # Zero out logits below the k-th value
                threshold = top_values[:, [-1]]  # (batch, 1)
                logits = logits.masked_fill(logits < threshold, -float("Inf"))

            # Sample from the distribution
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (batch, 1)

            # Append new token
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

    # ------------------------------------------------------------------
    # Parameter count
    # ------------------------------------------------------------------

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Return total (or trainable-only) parameter count."""
        params = (
            self.parameters() if not trainable_only
            else filter(lambda p: p.requires_grad, self.parameters())
        )
        return sum(p.numel() for p in params)


# ---------------------------------------------------------------------------
# Module-level helper (avoids circular import while keeping attention.py clean)
# ---------------------------------------------------------------------------

from .attention import MultiHeadAttention  # noqa: E402


def MultiHeadAttention_causal_mask(
    seq_len: int, device: torch.device
) -> torch.Tensor:
    """Thin wrapper around MultiHeadAttention.causal_mask."""
    return MultiHeadAttention.causal_mask(seq_len, device)
