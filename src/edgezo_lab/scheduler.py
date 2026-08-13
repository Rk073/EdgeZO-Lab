from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

from .budget import TransformerSpec, estimate_transformer_footprint, sparse_delta_mb


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    memory_mb: float
    adaptation_memory_fraction: float = 0.75
    target_local_step_ms: float = 1000.0
    bandwidth_mbps: float = 50.0

    @property
    def usable_memory_mb(self) -> float:
        return self.memory_mb * self.adaptation_memory_fraction


@dataclass(frozen=True)
class ScheduleDecision:
    feasible: bool
    mode: str
    sparse_fraction: float
    max_active_params: int
    local_steps: int
    estimated_total_mb: float
    estimated_delta_mb: float
    reason: str


def load_profiles(path: str | Path) -> dict[str, DeviceProfile]:
    data = yaml.safe_load(Path(path).read_text())
    out: dict[str, DeviceProfile] = {}
    for name, cfg in data["profiles"].items():
        out[name] = DeviceProfile(name=name, **cfg)
    return out


def choose_schedule(
    profile: DeviceProfile,
    spec: TransformerSpec,
    sparse_fractions: Iterable[float] = (1e-3, 5e-4, 1e-4, 5e-5, 1e-5),
) -> ScheduleDecision:
    """Transparent heuristic scheduler.

    It first checks whether the estimated inference footprint fits. Then it
    chooses the largest sparse-update budget whose delta buffer fits in the
    remaining memory. Local steps are reduced for low-bandwidth profiles so
    the demo does not imply that every client should do the same amount of work.
    """
    fp = estimate_transformer_footprint(spec)
    available = profile.usable_memory_mb
    if fp.total_mb > available:
        return ScheduleDecision(
            feasible=False,
            mode="offload_or_smaller_model",
            sparse_fraction=0.0,
            max_active_params=0,
            local_steps=0,
            estimated_total_mb=fp.total_mb,
            estimated_delta_mb=0.0,
            reason=(
                f"Estimated inference footprint {fp.total_mb:.1f} MB exceeds "
                f"usable budget {available:.1f} MB."
            ),
        )

    headroom = available - fp.total_mb
    selected = 0.0
    delta_mb = 0.0
    for fraction in sorted(sparse_fractions, reverse=True):
        candidate = sparse_delta_mb(spec.n_params, fraction)
        # keep half the headroom uncommitted for transient runtime buffers
        if candidate <= max(0.0, headroom * 0.5):
            selected = fraction
            delta_mb = candidate
            break

    if selected == 0.0:
        return ScheduleDecision(
            feasible=True,
            mode="prompt_only",
            sparse_fraction=0.0,
            max_active_params=0,
            local_steps=4,
            estimated_total_mb=fp.total_mb,
            estimated_delta_mb=0.0,
            reason="Model fits, but sparse parameter buffers have insufficient safe headroom.",
        )

    # A small, deterministic heuristic that can be replaced by a learned policy.
    local_steps = 12 if profile.bandwidth_mbps < 30 else 8 if profile.bandwidth_mbps < 150 else 5
    return ScheduleDecision(
        feasible=True,
        mode="sparse_zo",
        sparse_fraction=selected,
        max_active_params=max(1, int(spec.n_params * selected)),
        local_steps=local_steps,
        estimated_total_mb=fp.total_mb,
        estimated_delta_mb=delta_mb,
        reason="Largest configured sparse ZO budget that fits the conservative memory headroom.",
    )
