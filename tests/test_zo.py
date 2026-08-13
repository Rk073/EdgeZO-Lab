import numpy as np

from edgezo_lab.zo import SparseZOOptimizer


def test_sparse_zo_reduces_simple_quadratic():
    target = np.array([1.0, -2.0, 0.5, 3.0])
    x0 = np.zeros(4)

    def objective(x):
        return float(np.sum((x - target) ** 2))

    opt = SparseZOOptimizer(coords=np.arange(4), lr=0.03, epsilon=1e-2, seed=1)
    result = opt.run(x0, objective, steps=250)
    assert objective(result.x) < objective(x0)
