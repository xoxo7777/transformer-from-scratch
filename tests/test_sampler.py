"""
5 tests for sampling strategies (src/inference/sampler.py).

1. greedy_sample() always picks the argmax token
2. temperature_sample() with temperature -> 0 behaves like greedy
3. top_k_sample() restricts candidates to at most k tokens
4. top_p_sample() selects a token whose cumulative prob <= p boundary
5. Sampler.generate() produces exactly max_new_tokens new tokens
"""

import pytest
import torch
import torch.nn.functional as F

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.inference.sampler import greedy_sample, temperature_sample, top_k_sample, top_p_sample, Sampler
from src.model.transformer import GPTModel
from src.utils.config import ModelConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_logits(vocab_size: int = 100, hot_index: int = 7) -> torch.Tensor:
    """Return a 1-D logit vector with a clear maximum at hot_index."""
    logits = torch.zeros(vocab_size)
    logits[hot_index] = 100.0  # overwhelmingly high
    return logits


def make_model(vocab_size: int = 256) -> GPTModel:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        n_layers=2,
        n_heads=2,
        d_model=32,
        d_ff=128,
        max_seq_len=64,
        dropout=0.0,
    )
    m = GPTModel(cfg)
    m.eval()
    return m


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSamplers:
    def test_greedy_picks_argmax(self):
        """greedy_sample must always return the index of the maximum logit."""
        for hot in (0, 5, 42, 99):
            logits = make_logits(vocab_size=100, hot_index=hot)
            idx = greedy_sample(logits).item()
            assert idx == hot, f"Expected argmax={hot}, got {idx}"

    def test_temperature_near_zero_matches_greedy(self):
        """
        Extremely low temperature collapses the distribution to a point mass,
        so temperature_sample should return the argmax token.
        """
        hot = 13
        logits = make_logits(vocab_size=100, hot_index=hot)
        # Use a very small temperature (not exactly 0 since we disallow it)
        results = {temperature_sample(logits, temperature=1e-5).item() for _ in range(20)}
        assert results == {hot}, (
            f"Expected only token {hot} with near-zero temperature, got {results}"
        )

    def test_top_k_limits_candidates(self):
        """
        top_k_sample must only ever return a token within the top-k by logit value.
        We verify this by running many samples and checking no token outside top-k is selected.
        """
        vocab_size = 50
        k = 5
        # Give the top-k tokens high logits, the rest near-zero
        logits = torch.zeros(vocab_size)
        top_indices = list(range(k))  # indices 0..4 are the top-k
        for i in top_indices:
            logits[i] = 10.0 + i

        sampled = {top_k_sample(logits, k=k, temperature=1.0).item() for _ in range(100)}
        for token in sampled:
            assert token in top_indices, (
                f"top_k_sample returned token {token} which is outside top-{k}"
            )

    def test_top_p_cumulative_probability(self):
        """
        top_p_sample should draw from the nucleus (smallest set summing to >= p).
        With p=0.99 and a very peaked distribution, only 1-2 tokens should ever appear.
        """
        vocab_size = 100
        logits = torch.zeros(vocab_size)
        # Make token 0 dominate (>99% of probability mass)
        logits[0] = 50.0
        logits[1] = 1.0

        sampled = {top_p_sample(logits, p=0.99, temperature=1.0).item() for _ in range(50)}
        # Token 0 should be selected almost exclusively; token 1 occasionally
        assert 0 in sampled, "Dominant token 0 should appear in top-p samples"
        # No token beyond index 1 should have been selected
        unexpected = sampled - {0, 1}
        assert not unexpected, f"top_p_sample returned unexpected tokens: {unexpected}"

    def test_generate_sequence_length(self):
        """Sampler.generate() must return exactly max_new_tokens generated tokens."""
        model = make_model(vocab_size=256)
        sampler = Sampler(model, device="cpu")

        prompt_ids = [1, 2, 3]
        max_new = 15
        generated = sampler.generate(prompt_ids, max_new_tokens=max_new, strategy="greedy")
        assert len(generated) == max_new, (
            f"Expected {max_new} generated tokens, got {len(generated)}"
        )
