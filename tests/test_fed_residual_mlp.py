import numpy as np

from safegrid.models.fed_residual_mlp import (
    FedResidualMLP,
    parameter_bytes,
    set_parameters_ndarrays,
)


def test_parameter_roundtrip():
    model = FedResidualMLP(8, hidden=(16, 8), device="cpu")
    params = model.get_parameters()
    assert parameter_bytes(params) > 0
    model2 = FedResidualMLP(8, hidden=(16, 8), device="cpu")
    set_parameters_ndarrays(model2.model, params)
    for a, b in zip(model.get_parameters(), model2.get_parameters(), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_residual_predict_shape():
    from safegrid.models.fed_residual_mlp import TrainConfig

    model = FedResidualMLP(4, hidden=(8,), device="cpu")
    x = np.random.randn(32, 4).astype(np.float32)
    y = np.random.randn(32).astype(np.float32) * 100 + 5000
    base = y + np.random.randn(32).astype(np.float32) * 50
    model.fit_arrays(x, y, base, config=TrainConfig(local_epochs=1, batch_size=16))
    pred = model.predict_arrays(x, base)
    assert pred.shape == (32,)
    assert np.all(np.isfinite(pred))
