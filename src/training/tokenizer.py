"""
BPE Tokenizer wrapper around the `tokenizers` library.

Provides:
  - train_from_text(): trains a BPE model on raw text
  - encode() / decode(): standard encode/decode
  - save() / load(): persist and restore vocab + merges
  - Special tokens: [BOS], [EOS], [PAD], [UNK]
"""

from __future__ import annotations

import os
from typing import List, Optional

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.processors import TemplateProcessing


# Special token definitions
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"

SPECIAL_TOKENS = [BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN]


class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer backed by the `tokenizers` library.

    After training (or loading), the instance behaves like:

        tokenizer.encode("Hello world")   -> [id1, id2, ...]
        tokenizer.decode([id1, id2, ...]) -> "Hello world"
    """

    def __init__(self) -> None:
        self._tokenizer: Optional[Tokenizer] = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_from_text(
        self,
        text: str,
        vocab_size: int = 8000,
        min_frequency: int = 2,
    ) -> None:
        """
        Train a BPE tokenizer from a raw string.

        Parameters
        ----------
        text : str
            Full training corpus as a single string.
        vocab_size : int
            Target vocabulary size (including special tokens).
        min_frequency : int
            Minimum pair frequency for a merge to be learned.
        """
        # Write text to a temp file because BpeTrainer expects file paths
        import tempfile, os
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            f.write(text)

        tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()

        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            show_progress=False,
        )
        tokenizer.train([tmp_path], trainer)

        # Post-processing: wrap sequences with BOS / EOS
        bos_id = tokenizer.token_to_id(BOS_TOKEN)
        eos_id = tokenizer.token_to_id(EOS_TOKEN)
        tokenizer.post_processor = TemplateProcessing(
            single=f"{BOS_TOKEN}:0 $A:0 {EOS_TOKEN}:0",
            special_tokens=[
                (BOS_TOKEN, bos_id),
                (EOS_TOKEN, eos_id),
            ],
        )

        self._tokenizer = tokenizer

        # Clean up temp file
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    def train_from_file(
        self,
        file_path: str,
        vocab_size: int = 8000,
        min_frequency: int = 2,
    ) -> None:
        """Train directly from a text file path."""
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        self.train_from_text(text, vocab_size=vocab_size, min_frequency=min_frequency)

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Encode a string into a list of integer token IDs.

        Parameters
        ----------
        text : str
            Input text.
        add_special_tokens : bool
            Whether to prepend BOS and append EOS tokens.

        Returns
        -------
        List[int]
        """
        self._require_trained()
        encoding = self._tokenizer.encode(text)  # type: ignore[union-attr]
        ids = encoding.ids

        if not add_special_tokens:
            # Strip leading BOS and trailing EOS if they were added by post-processor
            bos_id = self.bos_id
            eos_id = self.eos_id
            if ids and ids[0] == bos_id:
                ids = ids[1:]
            if ids and ids[-1] == eos_id:
                ids = ids[:-1]

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode a list of token IDs back to a string.

        Parameters
        ----------
        ids : List[int]
            Token IDs.
        skip_special_tokens : bool
            If True, remove special tokens from the output.

        Returns
        -------
        str
        """
        self._require_trained()
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)  # type: ignore[union-attr]

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        """Encode a batch of strings."""
        self._require_trained()
        encodings = self._tokenizer.encode_batch(texts)  # type: ignore[union-attr]
        return [enc.ids for enc in encodings]

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, directory: str) -> None:
        """
        Save the tokenizer vocabulary and config to *directory*.

        Creates the directory if it does not exist.
        """
        self._require_trained()
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "tokenizer.json")
        self._tokenizer.save(path)  # type: ignore[union-attr]

    def load(self, directory: str) -> None:
        """
        Load a previously saved tokenizer from *directory*.
        """
        path = os.path.join(directory, "tokenizer.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Tokenizer not found at {path}")
        self._tokenizer = Tokenizer.from_file(path)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        self._require_trained()
        return self._tokenizer.get_vocab_size()  # type: ignore[union-attr]

    @property
    def bos_id(self) -> int:
        self._require_trained()
        return self._tokenizer.token_to_id(BOS_TOKEN)  # type: ignore[union-attr]

    @property
    def eos_id(self) -> int:
        self._require_trained()
        return self._tokenizer.token_to_id(EOS_TOKEN)  # type: ignore[union-attr]

    @property
    def pad_id(self) -> int:
        self._require_trained()
        return self._tokenizer.token_to_id(PAD_TOKEN)  # type: ignore[union-attr]

    @property
    def unk_id(self) -> int:
        self._require_trained()
        return self._tokenizer.token_to_id(UNK_TOKEN)  # type: ignore[union-attr]

    def is_trained(self) -> bool:
        return self._tokenizer is not None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_trained(self) -> None:
        if self._tokenizer is None:
            raise RuntimeError(
                "Tokenizer has not been trained or loaded. "
                "Call train_from_text() or load() first."
            )

    def __repr__(self) -> str:
        if self._tokenizer is None:
            return "BPETokenizer(untrained)"
        return f"BPETokenizer(vocab_size={self.vocab_size})"
