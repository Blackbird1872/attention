from typing import Callable
import numpy as np


class Loss:
    def __init__(
        self,
        loss: Callable[[np.ndarray, np.ndarray], float],
        loss_grad: Callable[[np.ndarray, np.ndarray], float],
    ) -> None:
        self.loss = loss
        self.loss_grad = loss_grad

