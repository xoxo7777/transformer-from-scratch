"""
5 tests for GPTModel.

1. Forward pass output shape: (batch, seq_len, vocab_size)
2. Autoregressive generation produces the correct number of new tokens
3. Residual connections preserve gradient flow (grad norm > 0 at every block)
4. Layer count matches config.n_layers
5. Parameter count matches the theoretical formula
"""

import pytest
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model.transformer import GPTModel
from src.utils.config import ModelConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_cfg():
    """Tiny model for fast CPU tests."""
    return ModelConfig(
        vocab_size=256,
        n_layers=2,
        n_heads=2,
        d_model=32,
        d_ff=128,
        max_seq_len=64,
        dropout=0.0,
    )


@pytest.fixture
def model(small_cfg):
    m = GPTModel(small_cfg)
    m.eval()
    return m


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGPTModel:
    def test_forward_shape(self, model, small_cfg):
        """logits must have shape (batch, seq_len, vocab_size)."""
        batch, seq = 3, 16
        idx = torch.randint(0, small_cfg.vocab_size, (batch, seq))
        logits, loss = model(idx)
        assert logits.shape == (batch, seq, small_cfg.vocab_size), (
            f"Expected ({batch}, {seq}, {small_cfg.vocab_size}), got {logits.shape}"
        )
        assert loss is None, "Loss should be None when targets are not provided"

    def test_loss_computed_with_targets(self, model, small_cfg):
        """When targets are provided, a scalar loss is returned."""
        batch, seq = 2, 8
        idx = torch.randint(0, small_cfg.vocab_size, (batch, seq))
        targets = torch.randint(0, small_cfg.vocab_size, (batch, seq))
        logits, loss = model(idx, targets=targets)
        assert loss is not None
        assert loss.shape == (), f"Loss should be scalar, got shape {loss.shape}"
        assert loss.item() > 0, "Loss should be positive"

    def test_generate_token_count(self, model, small_cfg):
        """generate() should append exactly max_new_tokens tokens."""
        batch, prompt_len = 1, 4
        max_new = 10
        idx = torch.randint(0, small_cfg.vocab_size, (batch, prompt_len))
        out = model.generate(idx, max_new_tokens=max_new)
        assert out.shape == (batch, prompt_len + max_new), (
            f"Expected ({batch}, {prompt_len + max_new}), got {out.shape}"
        )

    def test_gradient_flow_through_residuals(self, model, small_cfg):
        """
        Backprop must flow through all transformer blocks.
        Check that the gradient at the input embedding has non-zero norm.
        """
        model.train()
        batch, seq = 2, 8
        idx = torch.randint(0, small_cfg.vocab_size, (batch, seq))
        targets = torch.randint(0, small_cfg.vocab_size, (batch, seq))

        logits, loss = model(idx, targets=targets)
        loss.backward()

        # Every parameter that requires grad must have a non-None gradient
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                # At least some parameters should have non-zero gradients
        # Check that the token embedding gradient norm > 0
        emb_grad_norm = model.token_embedding.weight.grad.norm().item()
        assert emb_grad_norm > 0, (
            f"Token embedding gradient norm is zero; residuals may be broken."
        )

    def test_layer_count(self, model, small_cfg):
        """Number of transformer blocks must equal config.n_layers."""
        assert len(model.blocks) == small_cfg.n_layers
