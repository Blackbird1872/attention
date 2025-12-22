import math
import numpy as np


class FrequencyPositionalEncoder:
    def __init__(self, d_model: int) -> None:
        self.d_model = d_model

    def __call__(self, x: np.ndarray) -> np.ndarray:
        def get_encoding_comp(pos, dim):
            i = dim // 2
            if dim % 2 == 0:
                return math.sin(pos / (10000 ** ((2 * i) / self.d_model)))
            else:
                return math.cos(pos / (10000 ** ((2 * i) / self.d_model)))

        def get_pos_encoding(pos):
            return np.array([get_encoding_comp(pos, i) for i in range(self.d_model)])

        for pos in range(x.shape[0]):
            x[pos] = x[pos] + get_pos_encoding(pos)

        return x
