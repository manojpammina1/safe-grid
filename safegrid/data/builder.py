"""Sample dataset builder for Phase 0 smoke tests and CI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from safegrid.features.lags import add_lag_features
from safegrid.features.rolling import add_rolling_features
from safegrid.features.temporal import add_temporal_features
from safegrid.features.weather import add_weather_features


def generate_synthetic_hourly(
    start: str = "2024-01-01",
    n_days: int = 31,
    ba_ids: list[str] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate synthetic hourly load for development (1-month default)."""
    rng = np.random.default_rng(seed)
    ba_ids = ba_ids or ["BA_A", "BA_B"]
    hours = pd.date_range(start, periods=n_days * 24, freq="h")
    rows = []
    for ba in ba_ids:
        base = 5000 if ba == "BA_A" else 3000
        for ts in hours:
            hour = ts.hour
            dow = ts.dayofweek
            seasonal = 500 * np.sin(2 * np.pi * ts.dayofyear / 365)
            diurnal = 800 * np.sin(2 * np.pi * (hour - 6) / 24)
            weekend = -200 if dow >= 5 else 0
            noise = rng.normal(0, 100)
            demand = base + seasonal + diurnal + weekend + noise
            temp_f = 55 + 15 * np.sin(2 * np.pi * ts.dayofyear / 365) + rng.normal(0, 3)
            rows.append(
                {
                    "timestamp": ts,
                    "ba_id": ba,
                    "demand": max(demand, 100),
                    "temp_f": temp_f,
                }
            )
    return pd.DataFrame(rows)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_temporal_features(df, ts_col="timestamp")
    out = add_weather_features(out, temp_col="temp_f")
    out = add_lag_features(out, col="demand", group_col="ba_id")
    out = add_rolling_features(out, col="demand", group_col="ba_id")
    out["demand_same_hour_last_week"] = out.groupby("ba_id")["demand"].shift(168)
    return out.dropna().reset_index(drop=True)


def chronological_splits(
    df: pd.DataFrame,
    train_end: str = "2024-01-20",
    val_end: str = "2024-01-27",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ts = pd.to_datetime(df["timestamp"])
    train = df[ts <= pd.Timestamp(train_end)].copy()
    val = df[(ts > pd.Timestamp(train_end)) & (ts <= pd.Timestamp(val_end))].copy()
    test = df[ts > pd.Timestamp(val_end)].copy()
    return train, val, test


def build_sample_dataset(
    output_path: Path | str | None = None,
    n_days: int = 31,
    seed: int = 0,
) -> pd.DataFrame:
    if n_days < 8:
        raise ValueError("n_days must be >= 8 to support 168-hour lag features after dropna")
    raw = generate_synthetic_hourly(n_days=n_days, seed=seed)
    featured = engineer_features(raw)
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        featured.to_parquet(path, index=False)
    return featured


def load_or_build(output_path: Path | str, n_days: int = 31, seed: int = 0) -> pd.DataFrame:
    path = Path(output_path)
    if path.exists():
        return pd.read_parquet(path)
    return build_sample_dataset(path, n_days=n_days, seed=seed)
