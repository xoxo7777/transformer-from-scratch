"""
Download the Tiny Shakespeare dataset.

Source: Andrej Karpathy's char-rnn repository
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

The file is ~1 MB and contains all works of Shakespeare concatenated,
making it a convenient small benchmark for language model training.
"""

from __future__ import annotations

import os
import urllib.request

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)

DEFAULT_SAVE_PATH = "data/shakespeare.txt"


def download_shakespeare(
    save_path: str = DEFAULT_SAVE_PATH,
    force: bool = False,
) -> str:
    """
    Download Tiny Shakespeare and save to *save_path*.

    Parameters
    ----------
    save_path : str
        Destination file path.
    force : bool
        If True, re-download even if the file already exists.

    Returns
    -------
    str
        Absolute path of the saved file.
    """
    abs_path = os.path.abspath(save_path)
    if os.path.exists(abs_path) and not force:
        print(f"Dataset already exists at {abs_path}. Skipping download.")
        return abs_path

    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    print(f"Downloading Tiny Shakespeare from {SHAKESPEARE_URL} ...")
    urllib.request.urlretrieve(SHAKESPEARE_URL, abs_path)
    size_kb = os.path.getsize(abs_path) / 1024
    print(f"Saved {size_kb:.1f} KB -> {abs_path}")
    return abs_path


def load_shakespeare(save_path: str = DEFAULT_SAVE_PATH) -> str:
    """
    Return the text of the Tiny Shakespeare dataset, downloading it if necessary.

    Returns
    -------
    str
        Raw text content.
    """
    path = download_shakespeare(save_path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
