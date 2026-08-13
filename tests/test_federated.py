import numpy as np

from edgezo_lab.federated import ClientConfig, run_round


def test_federated_round_moves_from_origin():
    x = np.zeros(8)

    def obj1(v):
        return float(np.mean((v - 1.0) ** 2))

    def obj2(v):
        return float(np.mean((v + 0.5) ** 2))

    clients = [
        (obj1, ClientConfig("a", 1.0, np.arange(8), 8, lr=0.03, epsilon=1e-2, seed=1)),
        (obj2, ClientConfig("b", 1.0, np.arange(8), 8, lr=0.03, epsilon=1e-2, seed=2)),
    ]
    new_x, updates = run_round(x, clients)
    assert len(updates) == 2
    assert not np.allclose(new_x, x)
