"""Per-BA data partitioning for federated clients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from safegrid.config.forecast_task import FeatureTier, get_forecast_task
from safegrid.data.builder import chronological_splits
from safegrid.federated.features import resolve_feature_cols
from safegrid.federated.scaling import ResidualScaler


def ensure_demand_forecast(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure demand_forecast exists (EIA field or 24h lag proxy for synthetic data)."""
    out = df.copy()
    if "demand_forecast" not in out.columns:
        out["demand_forecast"] = out.groupby("ba_id")["demand"].shift(24)
    return out.dropna(subset=["demand_forecast"]).reset_index(drop=True)


def split_by_timestamp(
    df: pd.DataFrame,
    *,
    train_end: str,
    val_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return chronological_splits(df, train_end=train_end, val_end=val_end)


def list_bas(df: pd.DataFrame, bas: list[str] | None = None) -> list[str]:
    available = sorted(df["ba_id"].unique().tolist())
    if bas is None:
        return available
    missing = [b for b in bas if b not in available]
    if missing:
        raise ValueError(f"Unknown ba_id(s): {missing}. Available: {available}")
    return list(bas)


@dataclass(frozen=True)
class ClientArrays:
    ba_id: str
    x_train: np.ndarray
    y_train: np.ndarray
    base_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    base_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    base_test: np.ndarray
    feature_cols: list[str]
    n_train: int
    scaler: ResidualScaler


def _to_arrays(
    frame: pd.DataFrame,
    feature_cols: list[str],
    *,
    base_col: str,
    max_rows: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if max_rows is not None and len(frame) > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(frame), size=max_rows, replace=False)
        frame = frame.iloc[idx]
    x = frame[feature_cols].to_numpy(dtype=np.float32)
    y = frame["demand"].to_numpy(dtype=np.float32)
    base = frame[base_col].to_numpy(dtype=np.float32)
    return x, y, base


def build_client_arrays(
    df: pd.DataFrame,
    ba_id: str,
    *,
    feature_cols: list[str] | None = None,
    include_nowcast: bool = False,
    train_end: str = "2023-06-30",
    val_end: str = "2023-12-31",
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
    seed: int = 0,
    include_test: bool = True,
    preassigned_splits: bool = False,
    tier: FeatureTier | None = None,
) -> ClientArrays:
    """Build train/val/test numpy arrays for one BA client."""
    base_col = tier.residual_base if tier is not None else get_forecast_task().base_forecast
    data = df[df["ba_id"] == ba_id].dropna(subset=["demand", base_col])
    data = data.sort_values("timestamp").reset_index(drop=True)
    if tier is not None:
        feats = tier.resolve(data.columns)
        if feature_cols is not None and feature_cols != feats:
            raise ValueError("Tier inputs must match the configured allow-list exactly")
    else:
        feats = resolve_feature_cols(
            data.columns.tolist(), feature_cols=feature_cols, include_nowcast=include_nowcast
        )
    if preassigned_splits:
        train_df = data[data["split"] == "train"]
        val_df = data[data["split"] == "val"]
        test_df = data[data["split"] == "test"]
    else:
        train_df, val_df, test_df = split_by_timestamp(data, train_end=train_end, val_end=val_end)
    if not include_test:
        test_df = test_df.iloc[:0]
        if val_df.empty:
            raise ValueError(f"BA {ba_id}: empty validation split")
    if train_df.empty or (include_test and test_df.empty):
        raise ValueError(f"BA {ba_id}: empty split (train={len(train_df)} test={len(test_df)})")

    x_train, y_train, base_train = _to_arrays(
        train_df, feats, base_col=base_col, max_rows=max_train_rows, seed=seed
    )
    x_val, y_val, base_val = _to_arrays(
        val_df, feats, base_col=base_col, max_rows=max_eval_rows, seed=seed + 1
    )
    x_test, y_test, base_test = _to_arrays(
        test_df, feats, base_col=base_col, max_rows=max_eval_rows, seed=seed + 2
    )
    scaler = ResidualScaler.fit(x_train, y_train, base_train)

    return ClientArrays(
        ba_id=ba_id,
        x_train=x_train,
        y_train=y_train,
        base_train=base_train,
        x_val=x_val,
        y_val=y_val,
        base_val=base_val,
        x_test=x_test,
        y_test=y_test,
        base_test=base_test,
        feature_cols=feats,
        n_train=len(x_train),
        scaler=scaler,
    )


def build_all_clients(
    df: pd.DataFrame,
    bas: list[str] | None = None,
    **kwargs,
) -> dict[str, ClientArrays]:
    """Partition featured data into one ClientArrays per BA."""
    return {ba: build_client_arrays(df, ba, **kwargs) for ba in list_bas(df, bas)}
