import numpy as np

from safegrid.privacy.accountant import compute_epsilon, resolve_noise_multiplier
from safegrid.privacy.dp_fedavg import clip_client_update, dp_aggregate_updates


def test_resolve_noise_multiplier_positive():
    sigma = resolve_noise_multiplier(
        target_epsilon=1.0,
        target_delta=1e-5,
        sample_rate=1.0,
        steps=5,
    )
    assert sigma > 0


def test_higher_noise_lower_epsilon():
    eps_low = compute_epsilon(noise_multiplier=0.5, sample_rate=1.0, steps=5, delta=1e-5)
    eps_high = compute_epsilon(noise_multiplier=2.0, sample_rate=1.0, steps=5, delta=1e-5)
    assert eps_high < eps_low


def test_clip_reduces_update_norm():
    g = [np.ones(10, dtype=np.float32)]
    l = [np.ones(10, dtype=np.float32) * 100.0]
    clipped = clip_client_update(g, l, clip_norm=1.0)
    delta = np.concatenate([(c - g[0]).ravel() for c, g in zip(clipped, g)])
    assert np.linalg.norm(delta) <= 1.0 + 1e-5


def test_dp_noise_changes_aggregate():
    rng = np.random.default_rng(0)
    global_p = [np.zeros(8, dtype=np.float32)]
    local = [np.ones(8, dtype=np.float32) * 0.5]
    results = [(local, 100, {})]
    out, stats = dp_aggregate_updates(
        global_p,
        results,
        clip_norm=1.0,
        noise_multiplier=1.0,
        rng=rng,
    )
    assert stats["noise_std"] > 0
    assert not np.allclose(out[0], global_p[0])
