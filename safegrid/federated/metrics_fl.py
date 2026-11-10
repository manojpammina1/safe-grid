"""Federated experiment metrics (pooled, per-BA, fairness, communication)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from safegrid.evaluation.metrics import compute_all_point_metrics, normalized_mae
from safegrid.federated.partitions import ClientArrays
from safegrid.models.fed_residual_mlp import FedResidualMLP, parameter_bytes


def evaluate_clients(
    clients: dict[str, ClientArrays],
    model_by_ba: dict[str, FedResidualMLP],
    *,
    split: str = "test",
) -> dict[str, Any]:
    """Evaluate one model per BA on val or test split."""
    per_ba: dict[str, dict[str, float]] = {}
    y_all: list[np.ndarray] = []
    p_all: list[np.ndarray] = []

    for ba, arrays in clients.items():
        model = model_by_ba[ba]
        if split == "val":
            x, y, base = arrays.x_val, arrays.y_val, arrays.base_val
        else:
            x, y, base = arrays.x_test, arrays.y_test, arrays.base_test
        pred = model.predict_arrays(x, base, scaler=arrays.scaler)
        per_ba[ba] = compute_all_point_metrics(y, pred)
        per_ba[ba]["nmae"] = normalized_mae(y, pred)
        y_all.append(y)
        p_all.append(pred)

    y_cat = np.concatenate(y_all)
    p_cat = np.concatenate(p_all)
    pooled = compute_all_point_metrics(y_cat, p_cat)
    ba_maes = {ba: m["mae"] for ba, m in per_ba.items()}
    worst_ba = max(ba_maes, key=ba_maes.get)
    return {
        "pooled": pooled,
        "per_ba": per_ba,
        "worst_ba_mae": ba_maes[worst_ba],
        "worst_ba_id": worst_ba,
        "n_clients": len(per_ba),
    }


def frac_clients_beat_local(
    fl_per_ba: dict[str, dict[str, float]],
    local_per_ba: dict[str, dict[str, float]],
) -> float:
    if not fl_per_ba:
        return float("nan")
    wins = sum(
        1 for ba in fl_per_ba if fl_per_ba[ba]["mae"] < local_per_ba.get(ba, {}).get("mae", 1e99)
    )
    return float(wins / len(fl_per_ba))


def round_comm_bytes(parameters: list[np.ndarray], n_clients_sampled: int) -> dict[str, int]:
    """Dense parameter payload estimate (down + up per round)."""
    nbytes = parameter_bytes(parameters)
    return {
        "parameter_bytes": nbytes,
        "bytes_down_per_round": nbytes * n_clients_sampled,
        "bytes_up_per_round": nbytes * n_clients_sampled,
    }


def non_iid_demand_stats(df: pd.DataFrame, bas: list[str]) -> pd.DataFrame:
    """Simple non-IID table: per-BA demand mean/std on train split."""
    rows = []
    for ba in bas:
        sub = df[df["ba_id"] == ba]["demand"]
        rows.append(
            {
                "ba_id": ba,
                "demand_mean_mw": float(sub.mean()),
                "demand_std_mw": float(sub.std()),
                "n_hours": len(sub),
            }
        )
    return pd.DataFrame(rows).sort_values("demand_mean_mw", ascending=False)
