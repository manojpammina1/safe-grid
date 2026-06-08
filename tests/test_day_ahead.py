"""Day-ahead rolling block helpers."""

from __future__ import annotations

import pandas as pd

from safegrid.evaluation.day_ahead import (
    RolloutHistoryCache,
    iter_day_ahead_blocks,
    observed_history_through,
)


def test_rollout_history_cache_matches_observed():
    ctx = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-12-31", periods=24, freq="h"),
            "ba_id": "A",
            "demand": range(24),
        }
    )
    test = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=48, freq="h"),
            "ba_id": "A",
            "demand": range(100, 148),
        }
    )
    cache = RolloutHistoryCache(ctx, test)
    cutoff = pd.Timestamp("2024-01-01 12:00:00")
    expected = observed_history_through("A", cutoff, pd.concat([ctx, test], ignore_index=True))
    got = cache.history_through("A", cutoff)
    assert len(got) == len(expected)
    assert got["demand"].tolist() == expected["demand"].tolist()


def test_day_ahead_blocks_cover_test_hours():
    ts = pd.date_range("2024-01-01", periods=48, freq="h")
    df = pd.DataFrame({"timestamp": ts, "ba_id": "X", "demand": range(48)})
    test = df.iloc[24:]
    blocks = iter_day_ahead_blocks(test)
    assert len(blocks) == 1
    assert blocks[0].origin == pd.Timestamp("2024-01-01 23:00:00")
    assert len(blocks[0].index) == 24


def test_observed_history_no_future_peek():
    rows = []
    for h in range(72):
        rows.append(
            {
                "timestamp": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=h),
                "ba_id": "A",
                "demand": float(h),
            }
        )
    df = pd.DataFrame(rows)
    cutoff = pd.Timestamp("2024-01-02 12:00:00")
    hist = observed_history_through("A", cutoff, df)
    assert hist["demand"].max() == 36.0
    assert hist["timestamp"].max() == cutoff
