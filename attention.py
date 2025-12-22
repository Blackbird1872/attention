import numpy as np
from typing import Optional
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

    def get_q(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w_q

    def get_k(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w_k

    def get_v(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w_v

    def get_attention_scores(self, q: np.ndarray, k: np.ndarray) -> np.ndarray:
        return q @ k.T / math.sqrt(self.d_k)

    def softmax(self, a: np.ndarray) -> np.ndarray:
        e_x = np.exp(a - np.max(a, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        q = self.get_q(x)
        k = self.get_k(x)
        v = self.get_v(x)

        return self.softmax(self.get_attention_scores(q, k)) @ v
