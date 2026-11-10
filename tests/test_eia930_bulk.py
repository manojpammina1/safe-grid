"""Tests for the EIA-930 bulk CSV loader (offline — no network in CI)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from safegrid.data.eia930_bulk import (
    BulkBuildConfig,
    build_eia930_dataset_bulk,
    half_years_in_range,
    read_balance_csv,
)

BALANCE_HEADER = (
    "Balancing Authority,Data Date,Hour Number,Local Time at End of Hour,"
    "UTC Time at End of Hour,Demand Forecast (MW),Demand (MW),"
    "Net Generation (MW),Total Interchange (MW)"
)


def _fake_zip(path: Path, half_year: str, ba: str = "PJM") -> Path:
    rows = [BALANCE_HEADER]
    # 1/1/2024 1:00 AM end-of-hour -> 00:00 start-of-hour
    rows.append(f"{ba},01/01/2024,1,01/01/2024 1:00:00 AM,01/01/2024 6:00:00 AM,990,1000,1010,10")
    rows.append(f"{ba},01/01/2024,2,01/01/2024 2:00:00 AM,01/01/2024 7:00:00 AM,1090,1100,1110,20")
    csv_text = "\n".join(rows) + "\n"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"eia930-{half_year}-balance.csv", csv_text)
        z.writestr(f"eia930-{half_year}-interchange.csv", "x\n1\n")
    return path


def test_half_years_in_range_single_month():
    assert half_years_in_range("2024-01-01", "2024-01-31") == ["2024half1"]


def test_half_years_in_range_full_three_years():
    keys = half_years_in_range("2022-01-01", "2024-12-31")
    assert keys[0] == "2022half1"
    assert keys[-1] == "2024half2"
    assert len(keys) == 6


def test_half_years_in_range_spans_mid_year():
    assert half_years_in_range("2023-05-01", "2023-08-31") == ["2023half1", "2023half2"]


def test_read_balance_csv_schema_and_local_shift(tmp_path):
    zp = _fake_zip(tmp_path / "eia930-2024half1.zip", "2024half1")
    df = read_balance_csv(zp, ba_ids=["PJM"])
    assert list(df.columns) == [
        "timestamp",
        "timestamp_utc",
        "ba_id",
        "demand",
        "demand_forecast",
        "net_generation",
        "total_interchange",
    ]
    assert len(df) == 2
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert df["timestamp_utc"].iloc[0] == pd.Timestamp("2024-01-01 05:00:00Z")
    assert df["demand"].iloc[0] == 1000.0
    assert df["demand_forecast"].iloc[0] == 990.0


def test_read_balance_csv_filters_other_bas(tmp_path):
    zp = _fake_zip(tmp_path / "eia930-2024half1.zip", "2024half1", ba="ERCO")
    df = read_balance_csv(zp, ba_ids=["PJM"])
    assert df.empty


def test_wban_to_isd_station_mapping():
    from safegrid.data.noaa import BA_WEATHER_STATIONS, wban_to_isd_station

    assert BA_WEATHER_STATIONS["NYIS"] == wban_to_isd_station("94728")
    assert BA_WEATHER_STATIONS["NYIS"] == "72503394728"


def test_build_bulk_uses_cached_zip(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _fake_zip(cache / "eia930-2024half1.zip", "2024half1")
    cfg = BulkBuildConfig(
        start="2024-01-01",
        end="2024-01-31",
        cache_dir=str(cache),
        verify_checksum=False,
    )
    df, report = build_eia930_dataset_bulk(cfg, ba_ids=["PJM"])
    assert not df.empty
    assert set(df["ba_id"]) == {"PJM"}
    assert report.top_bas == ["PJM"]
    assert report.source.startswith("bulk_csv")


def test_resolve_ba_codes():
    from safegrid.data.eia930_bulk import resolve_ba_codes

    assert resolve_ba_codes(["SO", "APS", "PJM"]) == ["SOCO", "AZPS", "PJM"]
