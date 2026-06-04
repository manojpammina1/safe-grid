import numpy as np
import pytest

from safegrid.evaluation.metrics import (
    compute_all_point_metrics,
    coverage,
    crps_empirical,
    mae,
    peak_mae,
    pinball_loss,
    pinball_loss_multi,
    r2_score,
    rmse,
    top100_mape,
)


@pytest.fixture
def perfect_pred():
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    return y, y.copy()


@pytest.fixture
def noisy_pred():
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    p = y + np.array([1.0, -1.0, 2.0, -2.0, 0.5])
    return y, p


def test_mae_rmse_perfect(perfect_pred):
    y, p = perfect_pred
    assert mae(y, p) == 0.0
    assert rmse(y, p) == 0.0
    assert r2_score(y, p) == 1.0


def test_mae_rmse_noisy(noisy_pred):
    y, p = noisy_pred
    assert mae(y, p) == pytest.approx(1.3)
    assert rmse(y, p) > 0
    assert r2_score(y, p) < 1.0


def test_pinball_loss_median():
    y = np.array([0.0, 1.0, 2.0])
    p = np.array([0.0, 1.0, 2.0])
    assert pinball_loss(y, p, 0.5) == 0.0


def test_pinball_loss_multi():
    y = np.array([1.0, 2.0, 3.0])
    qs = np.column_stack([y - 1, y, y + 1])
    loss = pinball_loss_multi(y, qs, [0.1, 0.5, 0.9])
    assert loss >= 0


def test_crps_empirical():
    rng = np.random.default_rng(0)
    y = np.array([5.0, 10.0, 15.0])
    samples = rng.normal(y, 1.0, size=(100, 3))
    score = crps_empirical(y, samples)
    assert score >= 0


def test_coverage():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    lower = y - 0.5
    upper = y + 0.5
    assert coverage(y, lower, upper) == 1.0


def test_peak_mae_and_top100():
    y = np.arange(100, dtype=float)
    p = y + 1.0
    assert peak_mae(y, p, top_frac=0.05) == pytest.approx(1.0)
    assert top100_mape(y, p, k=1) == pytest.approx(1.0 / 99.0 * 100.0)


def test_compute_all_point_metrics(noisy_pred):
    y, p = noisy_pred
    m = compute_all_point_metrics(y, p)
    assert set(m.keys()) == {"mae", "rmse", "r2", "peak_mae", "top100_mape"}
