import numpy as np
import pytest

from safegrid.evaluation.conformal import SplitConformalPredictor
from safegrid.evaluation.metrics import coverage
from safegrid.evaluation.stats import (
    benjamini_hochberg,
    bootstrap_ci,
    diebold_mariano,
    mean_std_across_seeds,
    stationary_bootstrap,
    wilcoxon_signed_rank,
)


def test_diebold_mariano_identical_errors():
    e = np.random.default_rng(0).normal(0, 1, 100)
    stat, p = diebold_mariano(e, e)
    assert p == pytest.approx(1.0, abs=0.01)


def test_diebold_mariano_different():
    rng = np.random.default_rng(42)
    e1 = rng.normal(0, 1, 200)
    e2 = rng.normal(0.5, 1, 200)
    stat, p = diebold_mariano(e1, e2)
    assert p < 0.05


def test_benjamini_hochberg():
    pvals = np.array([0.001, 0.04, 0.03, 0.50, 0.60])
    reject, adj = benjamini_hochberg(pvals, alpha=0.05)
    assert reject[0]
    assert np.all(adj >= pvals)
    assert np.all(adj <= 1.0)


def test_stationary_bootstrap_length():
    data = np.arange(100, dtype=float)
    boot = stationary_bootstrap(data, n_bootstrap=50, block_mean=10, rng=np.random.default_rng(0))
    assert boot.shape == (50,)


def test_bootstrap_ci():
    data = np.random.default_rng(0).normal(5, 1, 500)
    point, lo, hi = bootstrap_ci(data, n_bootstrap=200, rng=np.random.default_rng(1))
    assert lo <= point <= hi


def test_mean_std_across_seeds():
    m, s = mean_std_across_seeds([0.9, 0.85, 0.88, 0.91, 0.87])
    assert 0.85 < m < 0.92
    assert s > 0


def test_conformal_coverage_on_validation():
    rng = np.random.default_rng(0)
    y = rng.normal(100, 10, 500)
    pred = y + rng.normal(0, 5, 500)
    cp = SplitConformalPredictor(alpha=0.10)
    cp.fit(y[:300], pred[:300])
    lo, hi = cp.predict_interval(pred[300:])
    cov = coverage(y[300:], lo, hi)
    assert 0.75 <= cov <= 1.0


def test_wilcoxon():
    rng = np.random.default_rng(0)
    e1 = np.abs(rng.normal(0, 1, 50))
    e2 = np.abs(rng.normal(0.5, 1, 50))
    stat, p = wilcoxon_signed_rank(e1, e2)
    assert 0 <= p <= 1
