"""Embedding management with support for encoding transformations.

This module provides the Embedder class for storing and retrieving vector
embeddings, with support for batch operations, serialization, and flexible
encoding pipelines.
"""

import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Iterable, Hashable, Union, Optional
from pydantic import BaseModel, ConfigDict, field_validator, field_serializer
from .encoding import Encoder, EncoderData


class Embedding(BaseModel):
    """Pydantic model for a single token-embedding pair.

    Attributes:
        token: Hashable token identifier
        embedding: Numpy array of embedding values
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    token: Hashable
    embedding: np.ndarray

    @field_validator("embedding", mode="before")
    @classmethod
    def convert_to_array(cls, v):
        """Convert list to numpy array on input"""
        if isinstance(v, list):
            return np.array(v, dtype=np.float64)
        return v

    @field_serializer("embedding")
    def serialize_embedding(self, embedding: np.ndarray) -> List[float]:
        """Convert numpy array to list for serialization"""
        return embedding.tolist()


class EmbedderData(BaseModel):
    """Data class for embeddings file format"""

    d_model: int
    embeddings: List[Embedding]
    encoders: List[EncoderData]


class Embedder:
    """A flexible embedding manager for storing and retrieving vector embeddings.

    Supports two indexing strategies:
    - Dictionary-based (default): Maps arbitrary hashable tokens to embeddings
    - Direct indexing: Treats integer tokens as direct indices into the embedding matrix

    Features:
    - Efficient batch operations with vectorized numpy operations
    - Read-only mode to prevent modifications after initialization
    - Serialization to/from JSON format
    - Automatic embedding generation for unknown tokens

    Args:
        d_model: Dimension of embedding vectors
        read_only: If True, prevents manual addition/modification of embeddings
        manage_indices: If True, uses dictionary mapping; if False, uses direct integer indexing

    Examples:
        >>> # Standard usage with token mapping
        >>> embedder = Embedder(d_model=128)
        >>> embedder.add_embedding("hello", np.random.rand(1, 128))
        >>> embeddings = embedder(["hello", "world"])

        >>> # Direct indexing mode (for positional embeddings)
        >>> pos_embedder = Embedder(d_model=128, manage_indices=False)
        >>> embeddings = pos_embedder([0, 1, 2, 3])
    """

    def __init__(
        self,
        d_model: int = 8,
        encoders: List[type[Encoder]] = [],
        read_only: bool = False,
    ) -> None:
        self._d_model = d_model
        self.encoders = [encoder(self._d_model) for encoder in encoders]
        self._token_to_idx: Dict[Hashable, int] = {}
        self._embedding_matrix = np.empty((0, self._d_model), dtype=np.float64)

        self._read_only = read_only

    def __call__(self, tokens: Iterable) -> np.ndarray:
        embeddings = np.vstack([self._get_embedding(token) for token in tokens])

        # Pass through encoders in series
        for encoder in self.encoders:
            embeddings = encoder(embeddings)

        return embeddings

    def add(self, tokens: Union[Hashable, List[Hashable]]) -> "Embedder":
        if self._read_only:
            raise NotImplementedError(
                f"Cannot manually add embeddings to read-only {self.__class__.__name__}"
            )

        # Normalize to list
        if not isinstance(tokens, list):
            tokens = [tokens]

        # Filter out tokens that already exist
        new_tokens = [t for t in tokens if self._get_token_idx(t) == -1]

        if not new_tokens:
            return self

        # Generate random embeddings for all new tokens at once
        n = len(new_tokens)
        embeddings = np.random.randn(n, self._d_model)
        # L2 normalize
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

        # Assign indices to all tokens at once
        start_idx = len(self._embedding_matrix)
        for i, token in enumerate(new_tokens):
            self._token_to_idx[token] = start_idx + i
        # Vstack all embeddings at once - much more efficient!
        self._embedding_matrix = np.vstack([self._embedding_matrix, embeddings])

        return self

    def load_embeddings(self, embeddings: List[Embedding]) -> "Embedder":
        """Load pre-computed embeddings from Embedding objects (used for deserialization)"""
        if self._read_only:
            raise NotImplementedError(
                f"Cannot manually add embeddings to read-only {self.__class__.__name__}"
            )

        if not embeddings:
            return self

        # Extract tokens and embeddings
        tokens = [emb.token for emb in embeddings]
        embedding_arrays = np.vstack([emb.embedding for emb in embeddings])

        # Validate shape
        if embedding_arrays.shape[1] != self._d_model:
            raise ValueError(
                f"Expected embeddings with d_model={self._d_model}, got {embedding_arrays.shape[1]}"
            )

        # Assign indices to all tokens
        start_idx = len(self._embedding_matrix)
        for i, token in enumerate(tokens):
            self._token_to_idx[token] = start_idx + i

        # Vstack all embeddings at once (don't pass through encoders - already encoded)
        self._embedding_matrix = np.vstack([self._embedding_matrix, embedding_arrays])

        return self

    def freeze(self) -> "Embedder":
        """Make this embedder read-only, preventing further modifications.
        Returns self for fluent chaining."""
        self._read_only = True
        return self

    # Serialization methods

    def dump(self) -> EmbedderData:
        """Export embeddings as EmbedderData model"""
        embeddings = [
            Embedding(token=token, embedding=self._embedding_matrix[idx : idx + 1])
            for token, idx in self._token_to_idx.items()
        ]
        return EmbedderData(
            d_model=self._d_model,
            embeddings=embeddings,
            encoders=[encoder.dump() for encoder in self.encoders],
        )

    def dump_file(self, path: str | Path) -> None:
        """Save embeddings to a JSON file"""
        path = Path(path)
        data = self.dump()

        with open(path, "w") as f:
            f.write(data.model_dump_json(indent=2))

    @staticmethod
    def load(data: EmbedderData) -> "Embedder":
        """Create a new Embedder instance from EmbedderData"""
        # Create empty embedder
        embedder = Embedder(d_model=data.d_model, encoders=[])

        # Restore encoder instances from data
        embedder.encoders = [Encoder.load(enc_data) for enc_data in data.encoders]

        # Load all embeddings (these are pre-computed, don't re-encode)
        embedder.load_embeddings(data.embeddings)

        return embedder

    @staticmethod
    def load_file(path: str | Path) -> "Embedder":
        """Create a new Embedder instance from a JSON file"""
        path = Path(path)

        with open(path, "r") as f:
            data = EmbedderData.model_validate_json(f.read())

        return Embedder.load(data)

    # Protected helper methods

    def _get_token_idx(self, token: Hashable) -> int:
        """Get the index for a token. Returns -1 if token not found."""
        return self._token_to_idx.get(token, -1)

    def _get_embedding(self, token: Hashable) -> np.ndarray:
        idx = self._get_token_idx(token)
        if idx == -1:
            # Generate and store embedding for unknown token
            self.add(token)
            # Get the index of the newly added token
            idx = self._get_token_idx(token)

        return self._embedding_matrix[idx : idx + 1]
