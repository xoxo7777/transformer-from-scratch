# src/data/__init__.py
from .shakespeare import download_shakespeare, load_shakespeare
from .prepare import prepare_data

__all__ = [
    "download_shakespeare",
    "load_shakespeare",
    "prepare_data",
]
