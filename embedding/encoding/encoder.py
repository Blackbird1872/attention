"""Base encoder classes and positional encoding implementation.

This module defines the abstract Encoder base class and the concrete
PositionEncoder implementation for adding positional information to embeddings.
"""

from typing import Any, Union, List, Dict
import numpy as np
from abc import abstractmethod, ABC
from pydantic import BaseModel
from pathlib import Path


class EncoderData(BaseModel):
    """Pydantic model for encoder configuration data.

    Attributes:
        encoder_type: String identifier for the encoder type
        d_model: Embedding dimension
        config: Additional configuration parameters
    """

    encoder_type: str
    d_model: int
    config: Dict[str, Any] = {}


class Encoder(ABC):
    """Abstract base class for embedding encoders.

    Encoders apply transformations to embeddings, such as adding
    positional information or other context-specific modifications.

    Attributes:
        _registry_name: Optional name for encoder registry auto-registration
        _d_model: Dimension of embeddings
    """

    _registry_name: str | None = None  # Override in subclasses for auto-registration

    def __init__(self, d_model: int) -> None:
        """Initialize encoder with embedding dimension.

        Args:
            d_model: Dimension of embeddings to encode
        """
        self._d_model = d_model

    def __call__(self, x: Union[List[np.ndarray], np.ndarray]) -> np.ndarray:
        """Apply encoding transformation to input.

        Normalizes input to 2D array format before encoding.

        Args:
            x: Input embeddings as list of arrays or numpy array

        Returns:
            Encoded embeddings as 2D numpy array
        """
        # Convert list of arrays to single stacked array
        if isinstance(x, list):
            x = np.vstack(x)
        # Ensure 2D array (add batch dimension if needed)
        elif isinstance(x, np.ndarray) and x.ndim == 1:
            x = x.reshape(1, -1)

        return self.encode(x)

    @abstractmethod
    def encode(self, x: np.ndarray) -> np.ndarray:
        """Encode input array to embeddings. Input is always 2D (batch_size, input_dim)."""
        pass

    def dump(self) -> EncoderData:
        """Export encoder configuration as EncoderData model.

        Subclasses should override this to include additional state.
        """
        registry_name = self._registry_name or self.__class__.__name__
        return EncoderData(encoder_type=registry_name, d_model=self._d_model)

    def dump_file(self, path: str | Path) -> None:
        """Save encoder configuration to a JSON file."""
        path = Path(path)
        data = self.dump()

        with open(path, "w") as f:
            f.write(data.model_dump_json(indent=2))

    @staticmethod
    def load(data: EncoderData) -> "Encoder":
        """Create an Encoder instance from EncoderData.

        Uses EncoderRegistry to instantiate the correct encoder type.
        For encoders with custom load methods, uses their specific implementation.
        """
        from .registry import EncoderRegistry

        # Get the encoder class
        encoder_class = EncoderRegistry._encoders.get(data.encoder_type)
        if encoder_class is None:
            raise KeyError(
                f"Encoder '{data.encoder_type}' not registered. Available: {list(EncoderRegistry._encoders.keys())}"
            )

        # Check if the encoder class has a custom load method
        if hasattr(encoder_class, "load") and encoder_class.load != Encoder.load:
            return encoder_class.load(data)

        # Default: create with d_model only
        return encoder_class(d_model=data.d_model)

    @staticmethod
    def load_file(path: str | Path) -> "Encoder":
        """Create an Encoder instance from a JSON file."""
        path = Path(path)

        with open(path, "r") as f:
            data = EncoderData.model_validate_json(f.read())

        return Encoder.load(data)


class PositionEncoder(Encoder):
    """Encoder that adds positional information to embeddings.

    Adds row indices as positional encodings to the embedding vectors.
    Supports setting a custom starting index for the position sequence.

    Attributes:
        _start: Starting position index (default: 0)
        _start_frozen: Whether the start index can be modified
    """

    _registry_name = "position"

    def __init__(self, d_model: int) -> None:
        """Initialize positional encoder.

        Args:
            d_model: Dimension of embeddings
        """
        super().__init__(d_model)

        self._start = 0
        self._start_frozen = False

    def set_start_idx(self, start: int) -> None:
        """Set the starting position index.

        Can only be called once. Subsequent calls will raise an error.

        Args:
            start: Starting position index

        Raises:
            ValueError: If start index has already been set
        """
        if self._start_frozen:
            raise ValueError("Start index is already frozen and cannot be modified")

        self._start = start
        self._start_frozen = True

    def dump(self) -> EncoderData:
        """Export PositionEncoder configuration including start position state."""
        return EncoderData(
            encoder_type=self._registry_name or self.__class__.__name__,
            d_model=self._d_model,
            config={"start": self._start, "start_frozen": self._start_frozen},
        )

    @staticmethod
    def load(data: EncoderData) -> "PositionEncoder":
        """Create PositionEncoder from EncoderData, restoring start position state."""
        encoder = PositionEncoder(d_model=data.d_model)

        if "start" in data.config:
            encoder._start = data.config["start"]
        if "start_frozen" in data.config:
            encoder._start_frozen = data.config["start_frozen"]

        return encoder

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Add positional encodings to input embeddings.

        Args:
            x: Token embeddings of shape (batch_size, d_model)

        Returns:
            Token embeddings + positional encodings of shape (batch_size, d_model)
        """
        batch_size = x.shape[0]

        # Generate positions for the sequence: [0, 1, 2, ..., batch_size-1]
        positions = np.arange(batch_size)

        # Create dimension indices (0, 1, 2, ..., d_model-1)
        dims = np.arange(self._d_model)

        # Compute i = dim // 2 for all dimensions
        i = dims // 2

        # Compute denominators: 10000^(2i/d_model) for all dimensions
        denominators = 10000 ** ((2 * i) / self._d_model)

        # Broadcast: positions (batch_size,) and denominators (d_model,)
        # Result: angles (batch_size, d_model)
        angles = positions[:, np.newaxis] / denominators[np.newaxis, :]

        # Create positional encodings
        pos_encodings = np.zeros((batch_size, self._d_model))

        # Apply sin to even dimensions, cos to odd dimensions
        pos_encodings[:, 0::2] = np.sin(angles[:, 0::2])  # Even indices
        pos_encodings[:, 1::2] = np.cos(angles[:, 1::2])  # Odd indices

        # Add positional encodings to token embeddings
        return x + pos_encodings
