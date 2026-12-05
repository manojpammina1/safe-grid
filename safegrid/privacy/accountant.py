"""Privacy accounting for DP-FedAvg (Opacus RDP accountant)."""

from __future__ import annotations

from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier


def resolve_noise_multiplier(
    *,
    target_epsilon: float,
    target_delta: float,
    sample_rate: float,
    steps: int,
) -> float:
    """Calibrate Gaussian noise multiplier for a target (ε, δ) budget."""
    if target_epsilon <= 0 or steps <= 0:
        return 0.0
    return float(
        get_noise_multiplier(
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            sample_rate=min(1.0, max(sample_rate, 1e-6)),
            steps=steps,
        )
    )


def compute_epsilon(
    *,
    noise_multiplier: float,
    sample_rate: float,
    steps: int,
    delta: float = 1e-5,
) -> float:
    """Realized ε after training given noise multiplier and sampling rate."""
    if noise_multiplier <= 0 or steps <= 0:
        return float("inf")
    accountant = RDPAccountant()
    for _ in range(steps):
        accountant.step(noise_multiplier=noise_multiplier, sample_rate=min(1.0, sample_rate))
    return float(accountant.get_epsilon(delta=delta))
