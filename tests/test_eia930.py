"""Tests for EIA-930 ETL (mocked API — no live calls in CI)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd

from safegrid.data.eia930 import (
    EIA930BuildConfig,
    _ba_stats,
    _day_chunks,
    _rows_to_frame,
    build_eia930_dataset,
    fetch_series_resilient,
    validate_monthly_demand,
)


def test_rows_to_frame():
    rows = [
        {"period": "2023-01-01T00", "value": 1000.0, "respondent": "PJM"},
        {"period": "2023-01-01T01", "value": 1100.0, "respondent": "PJM"},
    ]
    df = _rows_to_frame(rows, "PJM", "D")
    assert len(df) == 2
    assert df["metric"].iloc[0] == "D"
    assert df["value"].iloc[0] == 1000.0


def test_ba_stats_missing_pct():
    ts = pd.date_range("2024-01-01", periods=100, freq="h")
    df = pd.DataFrame({"timestamp": ts, "ba_id": "PJM", "demand": 1000.0})
    stats = _ba_stats(df, "2024-01-01", "2024-01-05")
    assert stats["ba_id"] == "PJM"
    assert stats["missing_pct"] >= 0


def test_build_eia930_dataset_mocked():
    mock_client = MagicMock()
    mock_client.rank_bas_by_demand.return_value = ["PJM", "ERCO"]

    def _mock_fetch(*args, **kwargs):
        ba = args[1] if len(args) > 1 else kwargs.get("ba_id", "PJM")
        start = args[2] if len(args) > 2 else "2024-01-01"
        end = args[3] if len(args) > 3 else "2024-01-02"
        return _mock_ba_df(ba, start, end)

    patch_target = "safegrid.data.eia930.fetch_ba_all_metrics"
    with patch(patch_target, side_effect=_mock_fetch):
        df, report = build_eia930_dataset(
            EIA930BuildConfig(start="2024-01-01", end="2024-01-02"),
            client=mock_client,
            ba_ids=["PJM", "ERCO"],
        )

    assert len(df) > 0
    assert set(df["ba_id"]) == {"PJM", "ERCO"}
    assert "demand" in df.columns
    assert len(report.top_bas) == 2


def _mock_ba_df(ba: str, start: str, end: str) -> pd.DataFrame:
    end_ts = min(pd.Timestamp(end), pd.Timestamp(start) + pd.Timedelta(hours=47))
    periods = pd.date_range(start, end_ts, freq="h")
    return pd.DataFrame(
        {
            "timestamp": periods,
            "ba_id": ba,
            "demand": 5000.0,
            "demand_forecast": 4900.0,
            "net_generation": 5100.0,
            "total_interchange": 100.0,
        }
    )


def test_fetch_series_resilient_splits_on_failure():
    client = MagicMock()
    call_count = 0

    def fake_fetch(respondent, metric_type, start, end, frequency="local-hourly", max_retries=None):
        nonlocal call_count
        call_count += 1
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        if (end_ts - start_ts).days + 1 > 3:
            raise RuntimeError("HTTP 504")
        periods = pd.date_range(start, end, freq="h")[:24]
        return pd.DataFrame(
            {
                "timestamp": periods,
                "ba_id": respondent,
                "value": 100.0,
                "metric": metric_type,
            }
        )

    client.fetch_series.side_effect = fake_fetch
    df = fetch_series_resilient(client, "PJM", "D", "2024-01-01", "2024-01-10", min_chunk_days=2)
    assert not df.empty
    assert call_count > 1


def test_day_chunks_weekly():
    chunks = list(_day_chunks("2024-01-01", "2024-01-31", chunk_days=7))
    assert len(chunks) >= 4
    assert chunks[0][0] == "2024-01-01"


def test_validate_monthly_demand_within_tolerance():
    mock_client = MagicMock()
    ts = pd.date_range("2023-01-01", periods=24 * 31, freq="h")
    df = pd.DataFrame({"timestamp": ts, "ba_id": "PJM", "demand": 100.0})

    mock_client.fetch_series.return_value = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2023-01-01")],
            "ba_id": ["PJM"],
            "value": [74400.0],
            "metric": ["D"],
        }
    )

    checks = validate_monthly_demand(mock_client, df, tolerance_pct=1.0)
    assert checks
    assert checks[0]["within_tolerance"] is True
