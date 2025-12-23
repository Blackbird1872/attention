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
