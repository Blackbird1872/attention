import numpy as np

from attention import AttentionHead
from pos_encoder import FrequencyPositionalEncoder


def main():
    d_model = 8
    d_k = 8
    seq_len = 4

    print(f"Configuration: d_model={d_model}, d_k={d_k}, seq_len={seq_len}")

    encoder = FrequencyPositionalEncoder(d_model)
    attention = AttentionHead(d_model, d_k)

    x = np.random.rand(seq_len, d_model)
    print(f"\nInput shape: {x.shape}")
    print(f"Input:\n{x}")

    x = encoder(x)
    print(f"\nAfter positional encoding:\n{x}")

    output = attention(x)
    print(f"\nAttention output shape: {output.shape}")
    print(f"Attention output:\n{output}")


if __name__ == "__main__":
    main()
