"""Per-BA feature/residual scaling for FedResidualMLP (train-fit only, no leakage)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _safe_std(std: np.ndarray | float) -> np.ndarray | float:
    if isinstance(std, np.ndarray):
        return np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return 1.0 if std < 1e-6 else float(std)


@dataclass(frozen=True)
class ResidualScaler:
    """Normalize features and residual targets per BA; fit on TRAIN split only."""

    feat_mean: np.ndarray
    feat_std: np.ndarray
    resid_mean: float
    resid_std: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, base: np.ndarray) -> ResidualScaler:
        feat_mean = x.mean(axis=0).astype(np.float32)
        feat_std = _safe_std(x.std(axis=0).astype(np.float32))
        residual = (y - base).astype(np.float64)
        resid_mean = float(residual.mean())
        resid_std = float(_safe_std(residual.std()))
        return cls(
            feat_mean=feat_mean,
            feat_std=feat_std.astype(np.float32),
            resid_mean=resid_mean,
            resid_std=resid_std,
        )

    @classmethod
    def identity(cls, n_features: int) -> ResidualScaler:
        return cls(
            feat_mean=np.zeros(n_features, dtype=np.float32),
            feat_std=np.ones(n_features, dtype=np.float32),
            resid_mean=0.0,
            resid_std=1.0,
        )

    def norm_x(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.feat_mean) / self.feat_std).astype(np.float32)

    def norm_r(self, y: np.ndarray, base: np.ndarray) -> np.ndarray:
        return (((y - base) - self.resid_mean) / self.resid_std).astype(np.float32)

    def denorm_r(self, r_norm: np.ndarray) -> np.ndarray:
        return (r_norm * self.resid_std + self.resid_mean).astype(np.float32)
