from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .zo import SparseZOOptimizer


@dataclass(frozen=True)
class ClientConfig:
    name: str
    weight: float
    coords: np.ndarray
    local_steps: int
    lr: float = 0.02
    epsilon: float = 1e-3
    seed: int = 0


@dataclass
class ClientUpdate:
    name: str
    weight: float
    x: np.ndarray
    final_loss: float
    n_objective_evals: int


def run_client(
    global_x: np.ndarray,
    objective: Callable[[np.ndarray], float],
    config: ClientConfig,
) -> ClientUpdate:
    opt = SparseZOOptimizer(
        coords=config.coords,
        lr=config.lr,
        epsilon=config.epsilon,
        seed=config.seed,
    )
    result = opt.run(global_x, objective, config.local_steps)
    final_loss = float(objective(result.x))
    # two evaluations for +/- plus one post-update evaluation per step, then final
    evals = config.local_steps * 3 + 1
    return ClientUpdate(config.name, config.weight, result.x, final_loss, evals)


def aggregate(global_x: np.ndarray, updates: list[ClientUpdate]) -> np.ndarray:
    if not updates:
        return global_x.copy()
    total_weight = sum(max(0.0, u.weight) for u in updates)
    if total_weight <= 0:
        raise ValueError("sum of client weights must be positive")
    out = np.zeros_like(global_x, dtype=np.float64)
    for update in updates:
        out += (max(0.0, update.weight) / total_weight) * update.x
    return out


def run_round(
    global_x: np.ndarray,
    clients: list[tuple[Callable[[np.ndarray], float], ClientConfig]],
) -> tuple[np.ndarray, list[ClientUpdate]]:
    updates = [run_client(global_x, objective, cfg) for objective, cfg in clients]
    return aggregate(global_x, updates), updates
