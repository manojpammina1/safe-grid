"""Economic value of forecast accuracy improvements (MAE → MWh → USD)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from safegrid.evaluation.metrics import mae


def compute_forecast_economic_value(
    y_true: np.ndarray,
    pred_challenger: np.ndarray,
    pred_baseline: np.ndarray,
    *,
    price_per_mwh: float = 45.0,
    price_sensitivity: tuple[float, ...] = (35.0, 45.0, 55.0),
    hours_per_year: float = 8760.0,
    calendar_hours: float | None = None,
) -> dict[str, Any]:
    """Translate absolute forecast error reduction into MWh and USD.

    Uses summed absolute error difference over the evaluation set (equivalent to
    MAE improvement × n). Price is a configurable wholesale / VOLL proxy ($/MWh).
    """
    y = np.asarray(y_true, dtype=float)
    p_c = np.asarray(pred_challenger, dtype=float)
    p_b = np.asarray(pred_baseline, dtype=float)
    n = len(y)
    if not (len(p_c) == len(p_b) == n):
        raise ValueError("y_true, pred_challenger, and pred_baseline must have equal length")

    abs_b = np.abs(y - p_b)
    abs_c = np.abs(y - p_c)
    mwh_saved_total = float(np.sum(abs_b - abs_c))
    mae_b = mae(y, p_b)
    mae_c = mae(y, p_c)
    mae_delta = mae_b - mae_c
    pct_improvement = 100.0 * mae_delta / mae_b if mae_b else 0.0

    eval_hours = float(n)
    cal_h = calendar_hours if calendar_hours is not None else eval_hours
    scale_to_year = hours_per_year / cal_h if cal_h else 1.0
    mwh_saved_annualized = mwh_saved_total * scale_to_year

    def _usd(mwh: float, price: float) -> float:
        return mwh * price

    sensitivity = {
        str(p): {
            "usd_eval_period": _usd(mwh_saved_total, p),
            "usd_annualized": _usd(mwh_saved_annualized, p),
        }
        for p in price_sensitivity
    }

    return {
        "n_observations": n,
        "eval_hours": eval_hours,
        "calendar_hours": cal_h,
        "annualization_factor": float(scale_to_year),
        "baseline_mae_mwh": float(mae_b),
        "challenger_mae_mwh": float(mae_c),
        "mae_improvement_mwh": float(mae_delta),
        "pct_mae_improvement": float(pct_improvement),
        "mwh_error_reduction_total": mwh_saved_total,
        "mwh_error_reduction_annualized": float(mwh_saved_annualized),
        "price_per_mwh_default": price_per_mwh,
        "usd_value_eval_period": _usd(mwh_saved_total, price_per_mwh),
        "usd_value_annualized": _usd(mwh_saved_annualized, price_per_mwh),
        "price_sensitivity_usd": sensitivity,
        "method_note": (
            "Sum of (|error_baseline| - |error_challenger|) over test rows. "
            "Annualized by scaling calendar span to 8760 h (multi-BA: use unique timestamps, not row count). "
            "Price is a configurable $/MWh proxy."
        ),
    }


def economic_value_from_predictions(
    pred_df: pd.DataFrame,
    *,
    challenger: str = "lightgbm",
    baseline: str = "day_ahead",
    price_per_mwh: float = 45.0,
) -> dict[str, Any]:
    """Compute pooled and per-BA economic value from baseline_comparison predictions."""
    wide = pred_df.pivot_table(
        index=["timestamp", "ba_id"],
        columns="model",
        values="y_pred",
        aggfunc="first",
    ).reset_index()
    y = pred_df.drop_duplicates(["timestamp", "ba_id"]).set_index(["timestamp", "ba_id"])["y_true"]
    wide = wide.set_index(["timestamp", "ba_id"])
    wide["y_true"] = y
    wide = wide.dropna(subset=[challenger, baseline, "y_true"]).reset_index()

    calendar_hours = float(pd.to_datetime(pred_df["timestamp"]).nunique())

    pooled = compute_forecast_economic_value(
        wide["y_true"].to_numpy(),
        wide[challenger].to_numpy(),
        wide[baseline].to_numpy(),
        price_per_mwh=price_per_mwh,
        calendar_hours=calendar_hours,
    )
    pooled["challenger"] = challenger
    pooled["baseline"] = baseline
    pooled["n_balancing_authorities"] = int(wide["ba_id"].nunique())

    per_ba: dict[str, dict[str, Any]] = {}
    for ba, g in wide.groupby("ba_id"):
        ba_cal = float(pd.to_datetime(g["timestamp"]).nunique())
        per_ba[str(ba)] = compute_forecast_economic_value(
            g["y_true"].to_numpy(),
            g[challenger].to_numpy(),
            g[baseline].to_numpy(),
            price_per_mwh=price_per_mwh,
            calendar_hours=ba_cal,
        )

    return {"pooled": pooled, "per_ba": per_ba}
