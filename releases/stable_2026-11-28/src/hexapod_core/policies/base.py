from abc import ABC, abstractmethod
from typing import Sequence

class ResidualPolicy(ABC):
    @abstractmethod
    def predict_residual(self, observation: Sequence[float]) -> list[float]:
        raise NotImplementedError
