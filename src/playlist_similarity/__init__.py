"""Audio embedding models for playlist similarity analysis."""

__version__ = "0.1.0"

from .data_prep import ensure_wavs
from .model_zoo import (
    available_models,
    get_embeddings,
    get_embeddings_with_chunks,
    get_embeddings_all_layers,
)

__all__ = [
    "__version__",
    "ensure_wavs",
    "available_models",
    "get_embeddings",
    "get_embeddings_with_chunks",
    "get_embeddings_all_layers",
]
