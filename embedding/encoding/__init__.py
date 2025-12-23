"""Encoding module for transforming embeddings.

Provides encoder classes for applying transformations to embeddings,
including positional encoding and a registry system for dynamic
encoder creation.
"""

from .registry import EncoderRegistry
from .encoder import Encoder, PositionEncoder, EncoderData

# Auto-register encoders
EncoderRegistry.register("position", PositionEncoder)

# Export for convenience
__all__ = [
    "EncoderRegistry",
    "Encoder",
    "PositionEncoder",
    "EncoderData",
]
