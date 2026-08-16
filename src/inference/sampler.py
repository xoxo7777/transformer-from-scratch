"""
Sampling strategies for autoregressive text generation.

Provides:
  - greedy_sample()    – always pick the highest-probability token
  - temperature_sample() – divide logits by temperature before softmax
  - top_k_sample()     – restrict to top-k tokens, then sample
  - top_p_sample()     – nucleus sampling: keep smallest set whose cumulative
                         probability >= p, then sample

All functions operate on a single-step logit vector (vocab_size,) or a
batched (batch, vocab_size) tensor and return the sampled token index tensor.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def greedy_sample(logits: torch.Tensor) -> torch.Tensor:
    """
    Pick the token with the highest logit (argmax).

    Parameters
    ----------
    logits : torch.Tensor
        Shape (vocab_size,) or (batch, vocab_size).

    Returns
    -------
    torch.Tensor
        Shape () or (batch,) — selected token indices.
    """
    return logits.argmax(dim=-1)


def temperature_sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Sample from softmax(logits / temperature).

    A temperature of 1.0 is neutral; < 1.0 sharpens (more deterministic);
    > 1.0 flattens (more random).  temperature -> 0 approaches greedy.

    Parameters
    ----------
    logits : torch.Tensor
        Shape (vocab_size,) or (batch, vocab_size).
    temperature : float
        Must be > 0.

    Returns
    -------
    torch.Tensor
        Shape () or (batch,).
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if temperature < 1e-6:
        # Effectively greedy
        return greedy_sample(logits)
    scaled = logits / temperature
    probs = F.softmax(scaled, dim=-1)
    batched = probs.dim() == 2
    if not batched:
        probs = probs.unsqueeze(0)
    idx = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (batch,)
    return idx if batched else idx.squeeze(0)


def top_k_sample(
    logits: torch.Tensor,
    k: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Top-k sampling: zero out all but the k highest logits, then sample.

    Parameters
    ----------
    logits : torch.Tensor
        Shape (vocab_size,) or (batch, vocab_size).
    k : int
        Number of top candidates to keep.
    temperature : float
        Applied before softmax.

    Returns
    -------
    torch.Tensor
        Shape () or (batch,).
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    batched = logits.dim() == 2
    if not batched:
        logits = logits.unsqueeze(0)  # (1, vocab_size)

    k = min(k, logits.size(-1))
    top_values, _ = torch.topk(logits, k, dim=-1)      # (batch, k)
    # Threshold: the k-th largest value per row
    threshold = top_values[:, [-1]]                     # (batch, 1)
    filtered = logits.masked_fill(logits < threshold, -float("Inf"))

    filtered = filtered / temperature
    probs = F.softmax(filtered, dim=-1)
    idx = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (batch,)
    return idx if batched else idx.squeeze(0)


def top_p_sample(
    logits: torch.Tensor,
    p: float = 0.9,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Nucleus (top-p) sampling: keep the smallest set of tokens whose cumulative
    probability is >= p, then sample from them.

    Parameters
    ----------
    logits : torch.Tensor
        Shape (vocab_size,) or (batch, vocab_size).
    p : float
        Cumulative probability threshold (0 < p <= 1).
    temperature : float
        Applied before softmax.

    Returns
    -------
    torch.Tensor
        Shape () or (batch,).
    """
    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0, 1], got {p}")
    batched = logits.dim() == 2
    if not batched:
        logits = logits.unsqueeze(0)  # (1, vocab_size)

    scaled = logits / temperature

    # Sort descending
    sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens that would push cumulative prob above p
    # (shift right by 1 so we keep the token that crosses the threshold)
    remove_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= p
    sorted_logits = sorted_logits.masked_fill(remove_mask, -float("Inf"))

    # Scatter back to original ordering
    # (batch, vocab_size) - scatter sorted_logits to original indices
    filtered = torch.zeros_like(scaled).scatter_(
        dim=-1, index=sorted_indices, src=sorted_logits
    )

    probs = F.softmax(filtered, dim=-1)
    idx = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (batch,)
    return idx if batched else idx.squeeze(0)


class Sampler:
    """
    Convenience wrapper that bundles all sampling strategies.

    Parameters
    ----------
    model : GPTModel
        The language model to sample from.
    device : torch.device | str
        Device for inference.
    """

    def __init__(self, model: "GPTModel", device: str | torch.device = "cpu") -> None:  # noqa: F821
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 200,
        strategy: str = "top_k",
        temperature: float = 1.0,
        top_k: Optional[int] = 50,
        top_p: float = 0.9,
    ) -> list[int]:
        """
        Generate tokens from a prompt.

        Parameters
        ----------
        prompt_ids : list[int]
            Token IDs of the prompt.
        max_new_tokens : int
            Number of tokens to generate.
        strategy : str
            One of "greedy", "temperature", "top_k", "top_p".
        temperature : float
            Temperature for sampling.
        top_k : int | None
            k for top-k sampling.
        top_p : float
            p for nucleus sampling.

        Returns
        -------
        list[int]
            Generated token IDs (not including the prompt).
        """
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        max_seq = self.model.config.max_seq_len
        generated = []

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -max_seq:]
            logits, _ = self.model(idx_cond)
            step_logits = logits[0, -1, :]  # (vocab_size,)

            if strategy == "greedy" or temperature < 1e-6:
                next_id = greedy_sample(step_logits)
            elif strategy == "top_k" and top_k is not None:
                next_id = top_k_sample(step_logits, k=top_k, temperature=temperature)
            elif strategy == "top_p":
                next_id = top_p_sample(step_logits, p=top_p, temperature=temperature)
            else:
                next_id = temperature_sample(step_logits, temperature=temperature)

            token = int(next_id.item())
            generated.append(token)
            idx = torch.cat([idx, torch.tensor([[token]], device=self.device)], dim=1)

        return generated
