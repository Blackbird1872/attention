"""Demonstration of attention mechanism training with backpropagation.

This script trains a single attention head to produce identity-like outputs,
where each position learns to attend primarily to itself. It demonstrates
the complete training loop including forward pass, loss computation,
backpropagation, and weight updates.
"""

import numpy as np

from attention import AttentionHead
from embedding.embedder import Embedder
from embedding.encoding import PositionEncoder


def mse_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Mean Squared Error loss function."""
    return np.mean((y_pred - y_true) ** 2)


def mse_grad(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Gradient of MSE loss with respect to predictions."""
    return 2 * (y_pred - y_true) / y_true.size


def main():
    """Run attention head training demonstration.

    Creates an attention head with positional encodings and trains it
    to produce identity-like outputs using gradient descent.
    Displays training progress and summary statistics.
    """
    d_model = 8
    d_k = 8
    seq_len = 4
    lr = 0.01
    num_iterations = 100

    print(f"Configuration: d_model={d_model}, d_k={d_k}, seq_len={seq_len}")
    print(f"Learning rate: {lr}, Iterations: {num_iterations}\n")

    # Create embedder with positional encoder
    embedder = Embedder(d_model=d_model, encoders=[PositionEncoder])
    attention = AttentionHead(d_model, d_k)

    # Create tokens for the sequence
    tokens = [f"token_{i}" for i in range(seq_len)]
    print(f"Tokens: {tokens}")

    # Get embeddings (random init + positional encoding applied)
    x = embedder(tokens)
    print(f"Embedding output shape: {x.shape}\n")

    # Create simple target: identity-like pattern
    # Each position should attend primarily to itself
    target = np.eye(seq_len, d_model)
    print(f"Target shape: {target.shape}")
    print(f"Target (indicator vectors):\n{target}\n")

    # Initial forward pass
    print("=" * 60)
    print("INITIAL FORWARD PASS")
    print("=" * 60)
    output_before = attention(x)
    loss_before = mse_loss(output_before, target)
    print(f"Loss: {loss_before:.6f}")
    print(f"Output:\n{output_before}\n")

    # Training loop
    print("=" * 60)
    print(f"TRAINING ({num_iterations} iterations)")
    print("=" * 60)

    for i in range(num_iterations):
        # Forward pass
        output = attention(x)
        loss = mse_loss(output, target)

        # Backward pass
        attention.backpropagate(target, mse_grad, lr=lr)

        # Print progress every 20 iterations
        if (i + 1) % 20 == 0:
            print(f"Iteration {i + 1:3d}: Loss = {loss:.6f}")

    print()

    # Final forward pass
    print("=" * 60)
    print("FINAL FORWARD PASS (after training)")
    print("=" * 60)
    output_after = attention(x)
    loss_after = mse_loss(output_after, target)
    print(f"Loss: {loss_after:.6f}")
    print(f"Output:\n{output_after}\n")

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Initial loss:  {loss_before:.6f}")
    print(f"Final loss:    {loss_after:.6f}")
    print(
        f"Loss reduction: {loss_before - loss_after:.6f} ({((loss_before - loss_after) / loss_before * 100):.1f}%)"
    )


if __name__ == "__main__":
    main()
