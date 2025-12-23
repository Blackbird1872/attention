import numpy as np
from typing import Optional, Callable
import math


class AttentionHead:

    def __init__(self, d_model: int, d_k: int, d_v: Optional[int] = None) -> None:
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
        return x @ self.w_q

    def _get_k(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w_k

    def _get_v(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w_v

    def _get_attention_scores(self, q: np.ndarray, k: np.ndarray) -> np.ndarray:
        return q @ k.T / math.sqrt(self.d_k)

    def _softmax(self, a: np.ndarray) -> np.ndarray:
        e_x = np.exp(a - np.max(a, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)

    def __call__(self, x: np.ndarray) -> np.ndarray:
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
