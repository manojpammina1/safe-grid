"""Day-ahead (h=24) rolling evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DayAheadBlock:
    """One day-ahead issuance: predict 24h of *forecast_day* using history through *origin*."""

    origin: pd.Timestamp
    forecast_day: pd.Timestamp
    index: pd.Index


def iter_day_ahead_blocks(test_df: pd.DataFrame) -> list[DayAheadBlock]:
    """Group hourly test rows by calendar day; origin = last hour before that day."""
    if test_df.empty:
        return []
    ts = pd.to_datetime(test_df["timestamp"])
    blocks: list[DayAheadBlock] = []
    for day in sorted(ts.dt.normalize().unique()):
        day_mask = ts.dt.normalize() == day
        idx = test_df.index[day_mask.to_numpy()]
        if len(idx) == 0:
            continue
        origin = day - pd.Timedelta(hours=1)
        blocks.append(DayAheadBlock(origin=origin, forecast_day=day, index=idx))
    return blocks


def observed_history_through(
    ba: str,
    cutoff: pd.Timestamp,
    history_df: pd.DataFrame,
    *,
    target_col: str = "demand",
) -> pd.DataFrame:
    """Actual demand and exogenous rows with timestamp <= cutoff (no future peeking)."""
    g = history_df[history_df["ba_id"].astype(str) == str(ba)].copy()
    g["timestamp"] = pd.to_datetime(g["timestamp"])
    return g[g["timestamp"] <= cutoff].sort_values("timestamp")


def merge_day_ahead_predictions(
    test_df: pd.DataFrame,
    predictions_by_index: dict[object, float],
    *,
    fallback: float = 0.0,
) -> np.ndarray:
    out = np.full(len(test_df), fallback, dtype=float)
    for i, idx in enumerate(test_df.index):
        if idx in predictions_by_index:
            out[i] = float(predictions_by_index[idx])
    return out


class RolloutHistoryCache:
    """Pre-merged rollout context + test frame for fast per-block history slices."""

    def __init__(self, rollout_context: pd.DataFrame, test_df: pd.DataFrame) -> None:
        ctx = rollout_context.copy()
        test = test_df.copy()
        ctx["timestamp"] = pd.to_datetime(ctx["timestamp"])
        test["timestamp"] = pd.to_datetime(test["timestamp"])
        ctx["ba_id"] = ctx["ba_id"].astype(str)
        test["ba_id"] = test["ba_id"].astype(str)

        full = pd.concat([ctx, test], ignore_index=True)
        full = full.sort_values(["ba_id", "timestamp"], kind="mergesort")
        self._by_ba: dict[str, pd.DataFrame] = {}
        for ba, g in full.groupby("ba_id", sort=False):
            g = g.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
            g["_ts_ns"] = g["timestamp"].astype("int64")
            self._by_ba[str(ba)] = g

    def history_through(self, ba: str, cutoff: pd.Timestamp) -> pd.DataFrame:
        g = self._by_ba.get(str(ba))
        if g is None or g.empty:
            return pd.DataFrame()
        end = int(g["_ts_ns"].searchsorted(cutoff.value, side="right"))
        if end == 0:
            return pd.DataFrame()
        return g.iloc[:end].drop(columns=["_ts_ns"])
