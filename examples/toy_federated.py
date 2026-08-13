"""CPU-only sanity check for heterogeneous sparse ZO federated optimization.

This is NOT an LLM result. It verifies that the scheduling and aggregation
plumbing works before expensive experiments are attempted.
"""

from __future__ import annotations

import numpy as np

from edgezo_lab.federated import ClientConfig, run_round


def quadratic(target: np.ndarray):
    def objective(x: np.ndarray) -> float:
        return float(np.mean((x - target) ** 2))
    return objective


def main() -> None:
    dim = 64
    rng = np.random.default_rng(7)
    global_x = np.zeros(dim)
    targets = [
        rng.normal(-0.7, 0.1, size=dim),
        rng.normal(0.2, 0.1, size=dim),
        rng.normal(1.0, 0.1, size=dim),
    ]
    budgets = [8, 24, 64]

    for rnd in range(12):
        clients = []
        for i, (target, budget) in enumerate(zip(targets, budgets)):
            coords = np.arange(budget)
            cfg = ClientConfig(
                name=f"client-{i}",
                weight=1.0,
                coords=coords,
                local_steps=6,
                lr=0.03,
                epsilon=1e-2,
                seed=1000 * rnd + i,
            )
            clients.append((quadratic(target), cfg))
        global_x, updates = run_round(global_x, clients)
        mean_loss = np.mean([u.final_loss for u in updates])
        print(f"round={rnd:02d} mean_client_loss={mean_loss:.6f} norm={np.linalg.norm(global_x):.3f}")


if __name__ == "__main__":
    main()
