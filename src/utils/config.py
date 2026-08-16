"""
Configuration dataclasses for model architecture and training.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Hyperparameters for the GPT-style transformer model."""

    # Vocabulary
    vocab_size: int = 8000

    # Architecture
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 384       # embedding / hidden dimension
    d_ff: int = 1536         # feed-forward inner dimension (typically 4 * d_model)
    max_seq_len: int = 256   # maximum sequence length (context window)
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )

    @property
    def d_k(self) -> int:
        """Dimension of each attention head."""
        return self.d_model // self.n_heads

    def num_parameters(self) -> int:
        """Rough parameter count for the full model (embeddings + blocks + head)."""
        # Token embedding + positional embedding
        embed = self.vocab_size * self.d_model + self.max_seq_len * self.d_model

        # Per transformer block:
        #   LayerNorm 1: 2 * d_model
        #   Attention Q/K/V: 3 * d_model * d_model  (+biases 3*d_model)
        #   Attention out:   d_model * d_model       (+bias d_model)
        #   LayerNorm 2: 2 * d_model
        #   FFN w1: d_model * d_ff  (+bias d_ff)
        #   FFN w2: d_ff * d_model  (+bias d_model)
        per_block = (
            2 * self.d_model  # ln1 gamma+beta
            + 3 * self.d_model * self.d_model + 3 * self.d_model  # QKV
            + self.d_model * self.d_model + self.d_model           # out proj
            + 2 * self.d_model  # ln2 gamma+beta
            + self.d_model * self.d_ff + self.d_ff                 # ffn w1
            + self.d_ff * self.d_model + self.d_model              # ffn w2
        )

        # Final LayerNorm + LM head (weight-tied to token embedding)
        final = 2 * self.d_model  # layer norm

        return embed + self.n_layers * per_block + final


@dataclass
class TrainConfig:
    """Hyperparameters for the training loop."""

    # Data
    data_path: str = "data/shakespeare.txt"
    tokenizer_path: str = "checkpoints/tokenizer"
    checkpoint_dir: str = "checkpoints"
    plot_dir: str = "plots"

    # Optimisation
    batch_size: int = 32
    lr: float = 3e-4
    min_lr: float = 1e-5
    warmup_steps: int = 100
    max_steps: int = 5000
    grad_clip: float = 1.0

    # Mixed precision
    use_amp: bool = True

    # Logging / checkpointing
    eval_interval: int = 250   # validate every N steps
    eval_steps: int = 50        # number of val batches per evaluation
    save_interval: int = 500   # save checkpoint every N steps
    log_interval: int = 10     # print loss every N steps

    # Tokenizer
    vocab_size: int = 8000
