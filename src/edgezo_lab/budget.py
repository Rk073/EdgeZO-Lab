from __future__ import annotations

from dataclasses import dataclass

MIB = 1024**2


@dataclass(frozen=True)
class TransformerSpec:
    n_params: int
    quant_bits: int = 16
    context_tokens: int = 2048
    hidden_size: int = 4096
    n_layers: int = 32
    kv_bytes_per_element: int = 2
    runtime_overhead_factor: float = 1.15


@dataclass(frozen=True)
class FootprintEstimate:
    weight_mb: float
    kv_cache_mb: float
    runtime_overhead_mb: float
    total_mb: float


def estimate_transformer_footprint(spec: TransformerSpec) -> FootprintEstimate:
    """Approximate resident memory for a decoder-only transformer.

    This is intentionally simple and conservative. Real runtimes differ due to
    GQA/MQA, allocator fragmentation, kernels, offloading, and implementation
    details. Use measured peak memory for paper-quality results.
    """
    if spec.n_params <= 0:
        raise ValueError("n_params must be positive")
    if spec.quant_bits <= 0:
        raise ValueError("quant_bits must be positive")
    if spec.context_tokens <= 0 or spec.hidden_size <= 0 or spec.n_layers <= 0:
        raise ValueError("context_tokens, hidden_size, and n_layers must be positive")

    weight_mb = spec.n_params * (spec.quant_bits / 8.0) / MIB
    # K and V for each layer. This is a full-hidden-size upper approximation.
    kv_bytes = 2 * spec.n_layers * spec.context_tokens * spec.hidden_size * spec.kv_bytes_per_element
    kv_cache_mb = kv_bytes / MIB
    base = weight_mb + kv_cache_mb
    runtime_overhead_mb = base * max(0.0, spec.runtime_overhead_factor - 1.0)
    return FootprintEstimate(
        weight_mb=weight_mb,
        kv_cache_mb=kv_cache_mb,
        runtime_overhead_mb=runtime_overhead_mb,
        total_mb=base + runtime_overhead_mb,
    )


def sparse_delta_mb(n_params: int, fraction: float, value_bytes: int = 4, index_bytes: int = 4) -> float:
    if n_params <= 0:
        raise ValueError("n_params must be positive")
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    active = int(n_params * fraction)
    return active * (value_bytes + index_bytes) / MIB
