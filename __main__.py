import numpy as np

from attention import AttentionHead
from embedding.embedder import Embedder
from embedding.encoding import PositionEncoder


def main():
    d_model = 8
    d_k = 8
    seq_len = 4

    print(f"Configuration: d_model={d_model}, d_k={d_k}, seq_len={seq_len}")

    # Create embedder with positional encoder
    embedder = Embedder(d_model=d_model, encoders=[PositionEncoder])
    attention = AttentionHead(d_model, d_k)

    # Create tokens for the sequence
    tokens = [f"token_{i}" for i in range(seq_len)]
    print(f"\nTokens: {tokens}")

    # Get embeddings (random init + positional encoding applied)
    x = embedder(tokens)
    print(f"\nEmbedding output shape: {x.shape}")
    print(f"Embeddings (with positional encoding):\n{x}")

    # Apply attention
    output = attention(x)
    print(f"\nAttention output shape: {output.shape}")
    print(f"Attention output:\n{output}")


if __name__ == "__main__":
    main()
