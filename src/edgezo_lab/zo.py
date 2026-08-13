from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

Objective = Callable[[np.ndarray], float]


@dataclass
class ZOHistoryItem:
    step: int
    loss: float
    loss_plus: float
    loss_minus: float
    directional_derivative: float


@dataclass
class ZOResult:
    x: np.ndarray
    history: list[ZOHistoryItem]


class SparseZOOptimizer:
    """Two-point zeroth-order SGD on a static sparse coordinate set.

    The optimizer needs only scalar objective evaluations. It never consumes
    gradients. This class is deliberately framework-agnostic; an objective can
    wrap NumPy, PyTorch, a local inference runtime, or an API.
    """

    def __init__(
        self,
        coords: Sequence[int],
        lr: float = 0.05,
        epsilon: float = 1e-3,
        seed: int = 0,
        scale_by_dim: bool = False,
    ) -> None:
        coords_arr = np.asarray(coords, dtype=np.int64)
        if coords_arr.ndim != 1 or len(coords_arr) == 0:
            raise ValueError("coords must be a non-empty 1D sequence")
        if len(np.unique(coords_arr)) != len(coords_arr):
            raise ValueError("coords must be unique")
        if epsilon <= 0 or lr <= 0:
            raise ValueError("epsilon and lr must be positive")
        self.coords = coords_arr
        self.lr = float(lr)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)
        self.scale_by_dim = scale_by_dim

    def run(self, x0: np.ndarray, objective: Objective, steps: int) -> ZOResult:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        x = np.asarray(x0, dtype=np.float64).copy()
        if self.coords.min() < 0 or self.coords.max() >= x.size:
            raise ValueError("coordinate out of range")

        history: list[ZOHistoryItem] = []
        for step in range(steps):
            direction = self.rng.choice((-1.0, 1.0), size=len(self.coords))
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[self.coords] += self.epsilon * direction
            x_minus[self.coords] -= self.epsilon * direction

            loss_plus = float(objective(x_plus))
            loss_minus = float(objective(x_minus))
            deriv = (loss_plus - loss_minus) / (2.0 * self.epsilon)
            scale = len(self.coords) if self.scale_by_dim else 1.0
            x[self.coords] -= self.lr * scale * deriv * direction
            loss = float(objective(x))
            history.append(
                ZOHistoryItem(
                    step=step,
                    loss=loss,
                    loss_plus=loss_plus,
                    loss_minus=loss_minus,
                    directional_derivative=deriv,
                )
            )
        return ZOResult(x=x, history=history)
