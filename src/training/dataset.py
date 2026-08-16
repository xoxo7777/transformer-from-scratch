"""
TextDataset: tokenises raw text and yields sliding-window (input, target) pairs.

Given a tokenised sequence [t0, t1, t2, ..., tN], a window of length
`block_size` produces:
  input  = [t_i,   t_{i+1}, ..., t_{i+block_size-1}]
  target = [t_{i+1}, ..., t_{i+block_size}]

i.e. every target token is the next token after the corresponding input.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """
    Character/token-level sliding-window dataset for language modelling.

    Parameters
    ----------
    token_ids : list[int]
        Full tokenised corpus as a flat list of token IDs.
    block_size : int
        Length of each input (and target) sequence.
    """

    def __init__(self, token_ids: list[int], block_size: int) -> None:
        if len(token_ids) <= block_size:
            raise ValueError(
                f"token_ids length ({len(token_ids)}) must be greater "
                f"than block_size ({block_size})"
            )
        self.block_size = block_size
        # Store as a tensor for fast slicing
        self.data = torch.tensor(token_ids, dtype=torch.long)

    def __len__(self) -> int:
        # Each starting position i in [0, len-block_size-1] yields one sample
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y
