from abc import ABC, abstractmethod
from typing import List, Callable, Optional, Union
import numpy as np


class Model(ABC):
    def __init__(self) -> None:
        self._training: bool = False
        self._loss: Optional[Callable[[np.ndarray, np.ndarray], float]] = None

    def set_loss(self, loss: Callable[[np.ndarray, np.ndarray], float]) -> "Model":
        self._loss = loss

        return self

    def set_training(self, train: bool = True):
        if train and not self._loss:
            raise ValueError(
                "Cannot set training mode: no loss function has been set. Call set_loss() first."
            )

        self._training = train

        return self

    @abstractmethod
    def __call__(self, x: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def backpropogate(self) -> None:
        pass


class CompositeModel(Model):
    def __init__(self) -> None:
        super().__init__()

        self._layers: List[Model] = []
        self._values: List[np.ndarray] = []

    def add(self, model: Union[List[Model], Model]) -> Model:
        if not isinstance(model, list):
            self._layers.append(model)
        else:
            self._layers.extend(model)

        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self._values = []
        for layer in self._layers:
            if self._training:
                self._values.append(x)

            x = layer(x)

        self._values.append(x)

        return x
