"""Rolling-origin cross-validation for time series."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CVFold:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def rolling_origin_cv(
    timestamps: pd.Series | np.ndarray,
    n_folds: int = 6,
    test_days: int = 30,
    val_days: int = 0,
    freq: str = "h",
) -> list[CVFold]:
    """Rolling-origin CV with refit at each fold boundary.

    Folds are constructed from the end of the series backward so the most
    recent fold uses the latest test window. Validation window (if val_days > 0)
    immediately precedes each test window within the train+val region.
    """
    ts = pd.to_datetime(np.asarray(timestamps))
    order = np.argsort(ts)
    ts_sorted = ts[order]

    test_delta = pd.Timedelta(days=test_days)
    val_delta = pd.Timedelta(days=val_days) if val_days > 0 else pd.Timedelta(0)

    end = pd.Timestamp(ts_sorted.max())
    raw_folds: list[CVFold] = []

    for _ in range(n_folds):
        fold_offset = len(raw_folds)
        test_end = end - fold_offset * test_delta
        test_start = test_end - test_delta + pd.Timedelta(hours=1)
        val_end = test_start - pd.Timedelta(hours=1)
        val_start = val_end - val_delta + pd.Timedelta(hours=1) if val_days > 0 else None

        test_mask = (ts_sorted >= test_start) & (ts_sorted <= test_end)
        if val_days > 0:
            val_mask = (ts_sorted >= val_start) & (ts_sorted <= val_end)
            train_mask = ts_sorted < val_start
        else:
            val_mask = np.zeros(len(ts_sorted), dtype=bool)
            train_mask = ts_sorted < test_start

        train_idx = order[train_mask]
        val_idx = order[val_mask]
        test_idx = order[test_mask]

        if len(test_idx) == 0 or len(train_idx) == 0:
            break

        raw_folds.append(
            CVFold(
                fold_id=fold_offset,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                train_start=pd.Timestamp(ts_sorted[train_mask].min()),
                train_end=pd.Timestamp(ts_sorted[train_mask].max()),
                test_start=pd.Timestamp(ts_sorted[test_mask].min()),
                test_end=pd.Timestamp(ts_sorted[test_mask].max()),
            )
        )

    raw_folds.reverse()
    return [
        CVFold(
            fold_id=i,
            train_idx=f.train_idx,
            val_idx=f.val_idx,
            test_idx=f.test_idx,
            train_start=f.train_start,
            train_end=f.train_end,
            test_start=f.test_start,
            test_end=f.test_end,
        )
        for i, f in enumerate(raw_folds)
    ]


def iter_folds(folds: list[CVFold]) -> Iterator[CVFold]:
    yield from folds
