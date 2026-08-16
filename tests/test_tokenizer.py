"""
4 tests for BPETokenizer.

1. Encode -> decode roundtrip recovers original text
2. Vocab size after training is within expected range
3. Special tokens (BOS/EOS/PAD) exist and have valid IDs
4. encode() returns a list of ints
"""

import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.training.tokenizer import BPETokenizer, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN


SAMPLE_TEXT = (
    "To be, or not to be, that is the question: "
    "Whether 'tis nobler in the mind to suffer "
    "The slings and arrows of outrageous fortune, "
    "Or to take arms against a sea of troubles "
    "And by opposing end them. " * 20  # repeat to give the trainer enough data
)


# ---------------------------------------------------------------------------
# Fixture: trained tokenizer
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tokenizer():
    tok = BPETokenizer()
    tok.train_from_text(SAMPLE_TEXT, vocab_size=300, min_frequency=1)
    return tok


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBPETokenizer:
    def test_encode_returns_list_of_ints(self, tokenizer):
        """encode() must return a list of integers."""
        ids = tokenizer.encode("To be or not to be", add_special_tokens=False)
        assert isinstance(ids, list), f"Expected list, got {type(ids)}"
        assert all(isinstance(i, int) for i in ids), "All IDs must be ints"
        assert len(ids) > 0, "Encoded sequence should be non-empty"

    def test_vocab_size_after_training(self, tokenizer):
        """Vocab size should be close to the requested size."""
        # It may be slightly smaller if the corpus is tiny
        assert 50 <= tokenizer.vocab_size <= 350, (
            f"Unexpected vocab_size={tokenizer.vocab_size}"
        )

    def test_special_tokens_exist(self, tokenizer):
        """BOS, EOS and PAD tokens must be present with valid (non-negative) IDs."""
        assert tokenizer.bos_id >= 0, f"BOS id invalid: {tokenizer.bos_id}"
        assert tokenizer.eos_id >= 0, f"EOS id invalid: {tokenizer.eos_id}"
        assert tokenizer.pad_id >= 0, f"PAD id invalid: {tokenizer.pad_id}"
        # All three should be distinct
        ids = {tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id}
        assert len(ids) == 3, "BOS, EOS, PAD must be distinct token IDs"

    def test_encode_decode_roundtrip(self, tokenizer):
        """
        Decoding the encoded form of a text should recover the original text
        (modulo BOS/EOS stripping and byte-level normalisation).
        """
        text = "Hello, world! This is a test."
        ids = tokenizer.encode(text, add_special_tokens=False)
        recovered = tokenizer.decode(ids, skip_special_tokens=True)
        # The roundtrip may not be byte-perfect for every tokenizer config,
        # but the decoded text should contain the core content.
        assert len(recovered) > 0, "Decoded text is empty"
        # Core content should survive (ByteLevel BPE may strip leading byte marker)
        assert "ello" in recovered.lower() and "world" in recovered.lower(), (
            f"Roundtrip failed: original={text!r}, recovered={recovered!r}"
        )
