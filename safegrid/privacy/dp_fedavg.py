"""Client-level DP-FedAvg: clip per-client updates, aggregate, add Gaussian noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from safegrid.privacy.accountant import compute_epsilon, resolve_noise_multiplier


@dataclass
class DPFedAvgConfig:
    """DP-FedAvg server mechanism (McMahan et al.-style update clipping + noise)."""

    enabled: bool = False
    clip_norm: float = 1.0
    noise_multiplier: float = 0.0
    target_epsilon: float | None = None
    target_delta: float = 1e-5
    seed: int = 0

    def resolved_noise_multiplier(
        self,
        *,
        sample_rate: float,
        num_rounds: int,
    ) -> float:
        if not self.enabled:
            return 0.0
        if self.noise_multiplier > 0:
            return self.noise_multiplier
        if self.target_epsilon is not None and self.target_epsilon > 0:
            return resolve_noise_multiplier(
                target_epsilon=self.target_epsilon,
                target_delta=self.target_delta,
                sample_rate=sample_rate,
                steps=num_rounds,
            )
        return 0.0


def clip_client_update(
    global_params: list[np.ndarray],
    local_params: list[np.ndarray],
    clip_norm: float,
) -> list[np.ndarray]:
    """Clip (local - global) to L2 norm ``clip_norm``; return clipped local weights."""
    deltas = [loc - glob for loc, glob in zip(local_params, global_params, strict=True)]
    flat = np.concatenate([d.ravel() for d in deltas])
    norm = float(np.linalg.norm(flat))
    scale = min(1.0, clip_norm / (norm + 1e-8))
    return [glob + scale * (loc - glob) for glob, loc in zip(global_params, local_params, strict=True)]


def dp_aggregate_updates(
    global_params: list[np.ndarray],
    results: list[tuple[list[np.ndarray], int, dict[str, float]]],
    *,
    clip_norm: float,
    noise_multiplier: float,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Weighted average of clipped client models + Gaussian noise on the aggregate update."""
    if not results:
        raise ValueError("No client results to aggregate")

    weights = np.array([n for _, n, _ in results], dtype=np.float64)
    weights /= weights.sum()
    n_sample = len(results)

    clipped_locals = [
        clip_client_update(global_params, local, clip_norm) for local, _, _ in results
    ]
    new_global = [
        sum(w * layer[i] for w, layer in zip(weights, clipped_locals, strict=True))
        for i in range(len(global_params))
    ]

    noise_stats: dict[str, float] = {
        "clip_norm": clip_norm,
        "noise_multiplier": noise_multiplier,
        "clients_sampled": float(n_sample),
        "noise_std": 0.0,
        "update_norm_before_noise": float(
            np.linalg.norm(
                np.concatenate([(n - g).ravel() for n, g in zip(new_global, global_params)])
            )
        ),
    }

    if noise_multiplier > 0:
        sigma = noise_multiplier * clip_norm / n_sample
        noise_stats["noise_std"] = sigma
        new_global = [
            layer + rng.normal(0.0, sigma, size=layer.shape).astype(layer.dtype)
            for layer in new_global
        ]

    return new_global, noise_stats


def privacy_metadata(
    dp: DPFedAvgConfig,
    *,
    sample_rate: float,
    num_rounds: int,
    noise_multiplier: float,
) -> dict[str, float | bool | None]:
    eps = None
    if dp.enabled and noise_multiplier > 0:
        eps = compute_epsilon(
            noise_multiplier=noise_multiplier,
            sample_rate=sample_rate,
            steps=num_rounds,
            delta=dp.target_delta,
        )
    return {
        "dp_enabled": dp.enabled,
        "clip_norm": dp.clip_norm,
        "noise_multiplier": noise_multiplier,
        "target_epsilon": dp.target_epsilon,
        "target_delta": dp.target_delta,
        "realized_epsilon": eps,
        "sample_rate": sample_rate,
        "num_rounds": float(num_rounds),
    }
