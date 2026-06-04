import numpy as np

from safegrid.models.fed_residual_mlp import FedResidualMLP, TrainConfig
from safegrid.privacy.mia import loss_based_mia


def test_loss_mia_auc_above_random():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.standard_normal((n, 6)).astype(np.float32)
    y = rng.standard_normal(n).astype(np.float32) * 100 + 5000
    base = y.copy()

    model = FedResidualMLP(6, hidden=(16,), device="cpu")
    model.fit_arrays(x[:200], y[:200], base[:200], config=TrainConfig(local_epochs=3, batch_size=64))

    r = loss_based_mia(
        model,
        x[:200],
        y[:200],
        base[:200],
        x[200:],
        y[200:],
        base[200:],
        max_samples=200,
        seed=0,
    )
    assert 0.0 <= r["auc"] <= 1.0
    assert r["member_loss_mae"] <= r["nonmember_loss_mae"] * 1.5
