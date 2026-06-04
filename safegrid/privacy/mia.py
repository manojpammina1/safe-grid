"""Membership inference attacks for FL models (loss-based + threshold)."""

from __future__ import annotations

from typing import Any

import numpy as np

from safegrid.evaluation.metrics import mae
from safegrid.models.fed_residual_mlp import FedResidualMLP, TrainConfig


def _per_sample_loss(
    model: FedResidualMLP,
    x: np.ndarray,
    y: np.ndarray,
    base: np.ndarray,
    *,
    scaler=None,
) -> np.ndarray:
    pred = model.predict_arrays(x, base, scaler=scaler)
    return np.abs(y - pred)


def loss_based_mia(
    model: FedResidualMLP,
    member_x: np.ndarray,
    member_y: np.ndarray,
    member_base: np.ndarray,
    nonmember_x: np.ndarray,
    nonmember_y: np.ndarray,
    nonmember_base: np.ndarray,
    *,
    max_samples: int = 2000,
    seed: int = 0,
    scaler=None,
) -> dict[str, Any]:
    """Score = negative loss (members should have lower loss). Returns AUC and summaries."""
    rng = np.random.default_rng(seed)

    def _subsample(x, y, b):
        n = len(x)
        if n <= max_samples:
            return x, y, b
        idx = rng.choice(n, size=max_samples, replace=False)
        return x[idx], y[idx], b[idx]

    mx, my, mb = _subsample(member_x, member_y, member_base)
    nx, ny, nb = _subsample(nonmember_x, nonmember_y, nonmember_base)

    member_scores = -_per_sample_loss(model, mx, my, mb, scaler=scaler)
    nonmember_scores = -_per_sample_loss(model, nx, ny, nb, scaler=scaler)

    y_true = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])
    scores = np.concatenate([member_scores, nonmember_scores])

    auc = _roc_auc(y_true, scores)
    return {
        "auc": auc,
        "member_loss_mae": float(mae(my, model.predict_arrays(mx, mb, scaler=scaler))),
        "nonmember_loss_mae": float(mae(ny, model.predict_arrays(nx, nb, scaler=scaler))),
        "n_member": int(len(member_scores)),
        "n_nonmember": int(len(nonmember_scores)),
        "attack": "loss_based",
    }


def mia_for_client(
    model: FedResidualMLP,
    arrays,
    *,
    max_samples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Members = train split; non-members = val split for one BA."""
    return loss_based_mia(
        model,
        arrays.x_train,
        arrays.y_train,
        arrays.base_train,
        arrays.x_val,
        arrays.y_val,
        arrays.base_val,
        max_samples=max_samples,
        seed=seed,
        scaler=arrays.scaler,
    )


def pooled_mia(
    clients: dict,
    models: dict[str, FedResidualMLP],
    *,
    max_samples_per_ba: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Pooled MIA across BAs; also per-BA AUC."""
    per_ba: dict[str, dict[str, Any]] = {}
    all_true: list[float] = []
    all_scores: list[float] = []

    for i, (ba, arrays) in enumerate(sorted(clients.items())):
        m = models[ba]
        r = mia_for_client(m, arrays, max_samples=max_samples_per_ba, seed=seed + i)
        per_ba[ba] = r
        rng = np.random.default_rng(seed + i)

        def _take(x, y, b):
            n = min(len(x), max_samples_per_ba // 2)
            if len(x) > n:
                idx = rng.choice(len(x), n, replace=False)
                return x[idx], y[idx], b[idx]
            return x, y, b

        mx, my, mb = _take(arrays.x_train, arrays.y_train, arrays.base_train)
        nx, ny, nb = _take(arrays.x_val, arrays.y_val, arrays.base_val)
        ms = -_per_sample_loss(m, mx, my, mb, scaler=arrays.scaler)
        ns = -_per_sample_loss(m, nx, ny, nb, scaler=arrays.scaler)
        all_true.extend([1.0] * len(ms) + [0.0] * len(ns))
        all_scores.extend(ms.tolist() + ns.tolist())

    y = np.array(all_true)
    pooled_auc = _roc_auc(y, np.array(all_scores))
    ba_aucs = [v["auc"] for v in per_ba.values()]
    return {
        "pooled_auc": pooled_auc,
        "mean_ba_auc": float(np.mean(ba_aucs)),
        "max_ba_auc": float(np.max(ba_aucs)),
        "per_ba": per_ba,
        "attack": "loss_based",
    }


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUC (no sklearn import; stable with torch on Windows)."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = 0.0
    for p in pos:
        diff += np.mean(p > neg) + 0.5 * np.mean(p == neg)
    return float(diff / len(pos))
