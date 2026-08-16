"""
Visualization utilities: loss curves and attention heatmaps.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless / server use
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def plot_loss_curve(
    train_losses: List[float],
    val_losses: Optional[List[float]] = None,
    val_steps: Optional[List[int]] = None,
    output_path: str = "plots/loss_curve.png",
    title: str = "Training Loss",
) -> str:
    """
    Plot training (and optionally validation) loss over steps.

    Parameters
    ----------
    train_losses:
        Loss value recorded at each training step.
    val_losses:
        Validation loss values (may be recorded less frequently).
    val_steps:
        Step indices at which validation losses were recorded.
        If None and val_losses is provided, evenly spaces them.
    output_path:
        File path to save the PNG.
    title:
        Figure title.

    Returns
    -------
    str
        Absolute path of the saved PNG file.
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    steps = list(range(1, len(train_losses) + 1))
    ax.plot(steps, train_losses, color="#4C72B0", linewidth=1.2, label="Train loss", alpha=0.85)

    if val_losses:
        if val_steps is None:
            # Evenly distribute val_steps across train range
            n = len(val_losses)
            total = len(train_losses)
            val_steps = [int(round(i * total / n)) for i in range(1, n + 1)]
        ax.plot(
            val_steps,
            val_losses,
            color="#DD8452",
            linewidth=1.8,
            linestyle="--",
            marker="o",
            markersize=4,
            label="Val loss",
        )

    ax.set_xlabel("Step", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    # Smoothed overlay (exponential moving average)
    if len(train_losses) > 20:
        ema = _ema(train_losses, alpha=0.05)
        ax.plot(steps, ema, color="#4C72B0", linewidth=2.0, alpha=0.5, linestyle="-", label="Train EMA")
        ax.legend(fontsize=11)

    fig.tight_layout()
    abs_path = os.path.abspath(output_path)
    fig.savefig(abs_path, dpi=150)
    plt.close(fig)
    return abs_path


def plot_attention_heatmap(
    attn_weights: "np.ndarray",
    tokens: Sequence[str],
    output_path: str = "plots/attention_heatmap.png",
    head: int = 0,
    title: str = "Attention Weights",
) -> str:
    """
    Visualise attention weights for a single head as a heatmap.

    Parameters
    ----------
    attn_weights:
        Array of shape (n_heads, seq_len, seq_len) or (seq_len, seq_len).
        Values should be attention probabilities (post-softmax).
    tokens:
        List of token strings for axis labels (length = seq_len).
    output_path:
        File path to save the PNG.
    head:
        Which attention head to visualise when multiple heads are provided.
    title:
        Figure title.

    Returns
    -------
    str
        Absolute path of the saved PNG file.
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    weights = np.array(attn_weights)
    if weights.ndim == 3:
        weights = weights[head]  # (seq_len, seq_len)

    seq_len = weights.shape[0]
    fig_size = max(6, seq_len * 0.5)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    im = ax.imshow(weights, cmap="Blues", aspect="auto", vmin=0.0, vmax=weights.max())

    ax.set_xticks(range(seq_len))
    ax.set_yticks(range(seq_len))
    ax.set_xticklabels(tokens, rotation=90, fontsize=max(6, 10 - seq_len // 8))
    ax.set_yticklabels(tokens, fontsize=max(6, 10 - seq_len // 8))
    ax.set_xlabel("Key position", fontsize=11)
    ax.set_ylabel("Query position", fontsize=11)
    ax.set_title(f"{title} (head {head})", fontsize=13, fontweight="bold")

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    abs_path = os.path.abspath(output_path)
    fig.savefig(abs_path, dpi=150)
    plt.close(fig)
    return abs_path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ema(values: List[float], alpha: float = 0.1) -> List[float]:
    """Exponential moving average for smoothing a loss curve."""
    result = []
    smoothed = values[0]
    for v in values:
        smoothed = alpha * v + (1 - alpha) * smoothed
        result.append(smoothed)
    return result
