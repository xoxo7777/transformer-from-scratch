"""
Data preparation: tokenise the corpus, split into train/val, return DataLoaders.

Usage
-----
    from src.data.prepare import prepare_data
    train_loader, val_loader, tokenizer = prepare_data(train_cfg, model_cfg)
"""

from __future__ import annotations

import os
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split

from ..training.tokenizer import BPETokenizer
from ..training.dataset import TextDataset
from ..utils.config import ModelConfig, TrainConfig
from .shakespeare import load_shakespeare


def prepare_data(
    train_cfg: TrainConfig,
    model_cfg: ModelConfig,
    val_fraction: float = 0.1,
) -> Tuple[DataLoader, DataLoader, BPETokenizer]:
    """
    End-to-end data preparation pipeline.

    Steps
    -----
    1. Download (or load) the Shakespeare corpus.
    2. Train (or load) a BPE tokenizer.
    3. Tokenise the full corpus.
    4. Split 90 / 10 into train / validation sets.
    5. Return DataLoader objects and the trained tokenizer.

    Parameters
    ----------
    train_cfg : TrainConfig
        Training configuration (paths, batch size, etc.).
    model_cfg : ModelConfig
        Model configuration (used for vocab_size and max_seq_len).
    val_fraction : float
        Fraction of tokens to reserve for validation.

    Returns
    -------
    train_loader, val_loader, tokenizer
    """
    # ------------------------------------------------------------------
    # 1. Load raw text
    # ------------------------------------------------------------------
    text = load_shakespeare(train_cfg.data_path)

    # ------------------------------------------------------------------
    # 2. Tokenizer: train or load
    # ------------------------------------------------------------------
    tokenizer = BPETokenizer()
    tokenizer_path = train_cfg.tokenizer_path

    if os.path.exists(tokenizer_path) and os.path.exists(
        os.path.join(tokenizer_path, "tokenizer.json")
    ):
        print(f"Loading tokenizer from {tokenizer_path}")
        tokenizer.load(tokenizer_path)
    else:
        print(f"Training BPE tokenizer (vocab_size={train_cfg.vocab_size}) ...")
        tokenizer.train_from_text(text, vocab_size=train_cfg.vocab_size)
        tokenizer.save(tokenizer_path)
        print(f"Tokenizer saved to {tokenizer_path}")

    # Keep model vocab_size consistent with the actual tokenizer
    model_cfg.vocab_size = tokenizer.vocab_size

    # ------------------------------------------------------------------
    # 3. Tokenise corpus
    # ------------------------------------------------------------------
    print("Tokenising corpus ...")
    # Encode without auto-adding BOS/EOS around the whole document —
    # the dataset creates sliding windows so we just want a flat token stream.
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    print(f"Corpus: {len(text):,} chars -> {len(token_ids):,} tokens")

    # ------------------------------------------------------------------
    # 4. Train / val split (by token count)
    # ------------------------------------------------------------------
    n_val = int(len(token_ids) * val_fraction)
    n_train = len(token_ids) - n_val

    train_ids = token_ids[:n_train]
    val_ids = token_ids[n_train:]

    block_size = model_cfg.max_seq_len

    train_dataset = TextDataset(train_ids, block_size=block_size)
    val_dataset = TextDataset(val_ids, block_size=block_size)

    print(
        f"Dataset split: train={len(train_dataset):,} samples, "
        f"val={len(val_dataset):,} samples  (block_size={block_size})"
    )

    # ------------------------------------------------------------------
    # 5. DataLoaders
    # ------------------------------------------------------------------
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(torch.cuda.is_available()),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(torch.cuda.is_available()),
        drop_last=False,
    )

    return train_loader, val_loader, tokenizer
