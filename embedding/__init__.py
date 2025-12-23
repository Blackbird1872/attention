"""Embedding module providing flexible token-to-vector mapping.

This module contains the Embedder class for managing embeddings and
the encoding submodule for applying transformations to embeddings.
"""

from .embedder import Embedder, EmbedderData, Embedding
from . import encoding

__all__ = ["Embedder", "EmbedderData", "Embedding", "encoding"]
