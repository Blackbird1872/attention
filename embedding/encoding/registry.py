"""Registry for dynamic encoder creation and management.

This module implements the Registry Factory pattern for encoders,
allowing encoders to be created by string identifiers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .encoder import Encoder


class EncoderRegistry:
    """Registry for encoder types, enabling dynamic encoder creation by name.

    Implements the Registry Factory pattern for encoders with uniform constructor signatures.

    Example:
        >>> # Create encoder by name
        >>> encoder = EncoderRegistry.create("random", d_model=128)

        >>> # Register custom encoder
        >>> class MyEncoder(Encoder):
        ...     def encode(self, x): ...
        >>> EncoderRegistry.register("custom", MyEncoder)
    """

    _encoders: dict[str, type[Encoder]] = {}

    @classmethod
    def register(cls, name: str, encoder_class: type[Encoder]) -> None:
        """Register an encoder class with a string identifier.

        Args:
            name: String identifier for the encoder
            encoder_class: Encoder class (must inherit from Encoder)
        """
        from .encoder import Encoder

        if not issubclass(encoder_class, Encoder):
            raise TypeError(f"{encoder_class} must be a subclass of Encoder")
        cls._encoders[name] = encoder_class

    @classmethod
    def create(cls, name: str, d_model: int, **kwargs) -> Encoder:
        """Create an encoder instance by name.

        Args:
            name: Registered encoder name
            d_model: Dimension of embeddings
            **kwargs: Additional arguments passed to encoder constructor

        Returns:
            Encoder instance

        Raises:
            KeyError: If encoder name not registered
        """
        if name not in cls._encoders:
            raise KeyError(
                f"Encoder '{name}' not registered. Available: {list(cls._encoders.keys())}"
            )
        return cls._encoders[name](d_model=d_model, **kwargs)

    @classmethod
    def list_encoders(cls) -> list[str]:
        """List all registered encoder names."""
        return list(cls._encoders.keys())

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if an encoder name is registered."""
        return name in cls._encoders
