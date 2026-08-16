"""
6 tests for MultiHeadAttention.

1. Output shape matches input
2. Causal mask zeroes out future attention weights
3. Multi-head split: d_k = d_model // n_heads
4. Attention weights sum to 1 over key dimension
5. Dropout is applied in training mode (weights not all equal to un-dropped)
6. Batch dimension handled correctly
"""

import math

import pytest
import torch
import torch.nn.functional as F

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model.attention import MultiHeadAttention


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def attn():
    return MultiHeadAttention(d_model=64, n_heads=4, dropout=0.0)


@pytest.fixture
def attn_with_dropout():
    return MultiHeadAttention(d_model=64, n_heads=4, dropout=0.9)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMultiHeadAttention:
    def test_output_shape(self, attn):
        """Output tensor shape must equal input shape."""
        batch, seq, d = 2, 10, 64
        x = torch.randn(batch, seq, d)
        out = attn(x)
        assert out.shape == (batch, seq, d), f"Expected {(batch, seq, d)}, got {out.shape}"

    def test_causal_mask_zeroes_future(self, attn):
        """
        With a causal mask, attention weights for future positions must be zero
        (after softmax the masked positions receive -inf logits -> 0 probability).
        """
        batch, seq, d = 1, 8, 64
        x = torch.randn(batch, seq, d)
        mask = MultiHeadAttention.causal_mask(seq, device=x.device)

        attn.eval()
        _ = attn(x, mask=mask)

        weights = attn._last_attn_weights  # (batch, n_heads, seq, seq)
        assert weights is not None, "Attention weights not stored"

        # For each query position i, all key positions j > i must have weight ~0
        for i in range(seq):
            for j in range(i + 1, seq):
                future_weight = weights[:, :, i, j]
                assert (
                    future_weight.abs().max().item() < 1e-6
                ), f"Future weight at (query={i}, key={j}) is non-zero: {future_weight}"

    def test_head_dimension(self):
        """d_k = d_model // n_heads."""
        d_model, n_heads = 128, 8
        attn = MultiHeadAttention(d_model=d_model, n_heads=n_heads, dropout=0.0)
        assert attn.d_k == d_model // n_heads

    def test_attention_weights_sum_to_one(self, attn):
        """Attention weights must sum to 1 over the key dimension."""
        batch, seq, d = 2, 6, 64
        x = torch.randn(batch, seq, d)
        mask = MultiHeadAttention.causal_mask(seq, device=x.device)

        attn.eval()
        _ = attn(x, mask=mask)

        weights = attn._last_attn_weights  # (batch, n_heads, seq, seq)
        sums = weights.sum(dim=-1)          # (batch, n_heads, seq)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), (
            f"Attention weights do not sum to 1: min={sums.min()}, max={sums.max()}"
        )

    def test_dropout_applied_in_training(self, attn_with_dropout):
        """
        With high dropout, repeated forward passes in train mode should produce
        different attention weight patterns (dropout introduces stochasticity).
        """
        attn_with_dropout.train()
        batch, seq, d = 2, 8, 64
        x = torch.randn(batch, seq, d)
        mask = MultiHeadAttention.causal_mask(seq, device=x.device)

        outs = [attn_with_dropout(x, mask=mask).detach().clone() for _ in range(5)]
        # At least one pair of outputs should differ due to dropout
        all_same = all(torch.allclose(outs[0], outs[i], atol=1e-6) for i in range(1, 5))
        assert not all_same, "Expected stochastic outputs due to dropout, but all were identical"

    def test_batch_dimension(self, attn):
        """Model must handle various batch sizes without error."""
        d = 64
        for batch in (1, 4, 16):
            seq = 12
            x = torch.randn(batch, seq, d)
            out = attn(x)
            assert out.shape == (batch, seq, d)
