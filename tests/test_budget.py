from edgezo_lab.budget import TransformerSpec, estimate_transformer_footprint, sparse_delta_mb
from edgezo_lab.scheduler import DeviceProfile, choose_schedule


def test_4bit_weights_are_smaller_than_16bit():
    a = estimate_transformer_footprint(TransformerSpec(n_params=1_000_000, quant_bits=4))
    b = estimate_transformer_footprint(TransformerSpec(n_params=1_000_000, quant_bits=16))
    assert a.weight_mb < b.weight_mb


def test_sparse_delta_scales_with_fraction():
    assert sparse_delta_mb(10_000_000, 1e-3) > sparse_delta_mb(10_000_000, 1e-4)


def test_scheduler_rejects_impossible_model():
    profile = DeviceProfile(name="tiny", memory_mb=256, adaptation_memory_fraction=0.8)
    spec = TransformerSpec(n_params=7_000_000_000, quant_bits=4)
    decision = choose_schedule(profile, spec)
    assert not decision.feasible
