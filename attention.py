"""Implementation of a single attention head with backpropagation.

This module provides the AttentionHead class, which implements the scaled
dot-product attention mechanism as described in "Attention Is All You Need".
"""

import numpy as np
from typing import Optional, Callable
import math


class AttentionHead:
    """A single attention head implementing scaled dot-product attention.

    The attention mechanism computes weighted combinations of value vectors,
    where the weights are determined by the compatibility between query and
    key vectors.

    Attributes:
        d_model: Dimension of input embeddings
        d_k: Dimension of key and query vectors
        d_v: Dimension of value vectors (defaults to d_k if not specified)
        w_q: Weight matrix for query projection
        w_k: Weight matrix for key projection
        w_v: Weight matrix for value projection

    Example:
        >>> attention = AttentionHead(d_model=512, d_k=64, d_v=64)
        >>> x = np.random.randn(10, 512)  # 10 tokens, 512-dim embeddings
        >>> output = attention(x)  # Shape: (10, 64)
    """

    def __init__(self, d_model: int, d_k: int, d_v: Optional[int] = None) -> None:
        """Initialize the attention head with random weight matrices.

        Weights are initialized using He initialization scaled for the
        combined input and output dimensions.

        Args:
            d_model: Dimension of input embeddings
            d_k: Dimension of key and query projections
            d_v: Dimension of value projection (defaults to d_k)
        """
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v if d_v else d_k

        self.w_k = np.random.randn(self.d_model, self.d_k) * np.sqrt(
            2.0 / (self.d_model + self.d_k)
        )
        self.w_q = np.random.randn(self.d_model, self.d_k) * np.sqrt(
            2.0 / (self.d_model + self.d_k)
        )

        self.w_v = np.random.randn(self.d_model, self.d_v) * np.sqrt(
            2.0 / (self.d_model + self.d_v)
        )

    def _get_q(self, x: np.ndarray) -> np.ndarray:
        """Project input to query vectors."""
        return x @ self.w_q

    def _get_k(self, x: np.ndarray) -> np.ndarray:
        """Project input to key vectors."""
        return x @ self.w_k

    def _get_v(self, x: np.ndarray) -> np.ndarray:
        """Project input to value vectors."""
        return x @ self.w_v

    def _get_attention_scores(self, q: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Compute scaled dot-product attention scores."""
        return q @ k.T / math.sqrt(self.d_k)

    def _softmax(self, a: np.ndarray) -> np.ndarray:
        """Apply softmax with numerical stability."""
        e_x = np.exp(a - np.max(a, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Compute attention output for input embeddings.

        Performs the forward pass of the attention mechanism:
        1. Project input to queries, keys, and values
        2. Compute attention scores
        3. Apply softmax to get attention weights
        4. Compute weighted sum of values

        Args:
            x: Input embeddings of shape (seq_len, d_model)

        Returns:
            Attention output of shape (seq_len, d_v)
        """
        self._x = x
        self._q = self._get_q(x)
        self._k = self._get_k(x)
        self._v = self._get_v(x)

        self._s = self._get_attention_scores(self._q, self._k)
        self._a = self._softmax(self._s)
        self._output = self._a @ self._v

        return self._output

    def backpropagate(
        self,
        expected: np.ndarray,
        loss_grad: Callable[[np.ndarray, np.ndarray], np.ndarray],
        lr: float = 0.001,
    ) -> np.ndarray:
        """Perform backpropagation and update weights.

        Computes gradients of the loss with respect to all weight matrices
        and updates them using gradient descent. Also computes gradient with
        respect to the input for potential upstream propagation.

        Args:
            expected: Target output values of shape (seq_len, d_v)
            loss_grad: Function that computes gradient of loss w.r.t. predictions
            lr: Learning rate for gradient descent (default: 0.001)

        Returns:
            Gradient with respect to input x of shape (seq_len, d_model)
        """
        d_output = loss_grad(self._output, expected)

        d_v = self._a.T @ d_output

        d_wv = self._x.T @ d_v

        d_a = d_output @ self._v.T

        d_softmax = self._a * (d_a - (d_a * self._a).sum(axis=-1, keepdims=True))

        d_k = (1 / math.sqrt(self.d_k)) * d_softmax.T @ self._q
        d_q = (1 / math.sqrt(self.d_k)) * d_softmax @ self._k

        d_wk = self._x.T @ d_k
        d_wq = self._x.T @ d_q

        d_x = d_q @ self.w_q.T + d_k @ self.w_k.T + d_v @ self.w_v.T

        self.w_v = self.w_v - lr * d_wv
        self.w_k = self.w_k - lr * d_wk
        self.w_q = self.w_q - lr * d_wq

        return d_x
