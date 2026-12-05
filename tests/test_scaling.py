import numpy as np

from safegrid.federated.scaling import ResidualScaler


def test_scaler_norm_denorm_roundtrip():
    x = np.array([[1000.0, 0.5, -0.2], [2000.0, -0.5, 0.8]], dtype=np.float32)
    y = np.array([5100.0, 5200.0], dtype=np.float32)
    base = np.array([5000.0, 5000.0], dtype=np.float32)
    s = ResidualScaler.fit(x, y, base)
    r = s.norm_r(y, base)
    np.testing.assert_allclose(s.denorm_r(r), y - base, rtol=1e-5)
    x_n = s.norm_x(x)
    np.testing.assert_allclose((x - s.feat_mean) / s.feat_std, x_n, rtol=1e-5)


def test_scaler_fit_train_only_stats():
    x = np.random.randn(100, 4).astype(np.float32) * 100
    y = np.random.randn(100).astype(np.float32) * 500 + 5000
    base = y + np.random.randn(100).astype(np.float32) * 20
    s = ResidualScaler.fit(x, y, base)
    assert s.feat_mean.shape == (4,)
    assert s.feat_std.shape == (4,)
    assert s.resid_std > 0
