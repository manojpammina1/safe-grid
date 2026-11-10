"""Offline regressions for NOAA's source-specific clocks."""

from types import SimpleNamespace

import pandas as pd

from safegrid.data.noaa import NOAAClient, join_weather_to_load


def test_lcd_weather_uses_ba_reporting_clock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NOAA_API_TOKEN", "test")
    cache = tmp_path / "data" / "raw" / "noaa"
    cache.mkdir(parents=True)
    pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-02-01 12:00", "2024-06-01 12:00"]),
        "temp_f": [38.0, 72.0],
    }).to_parquet(cache / "lcd_USW00094846_2024.parquet", index=False)
    load = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-02-01 13:00", "2024-06-01 12:00"]),
        "ba_id": ["MISO", "MISO"],
    })

    joined = join_weather_to_load(load, request_delay_sec=0, allow_proxy_fallback=False)

    assert joined["temp_f"].tolist() == [38.0, 72.0]


def test_global_hourly_fallback_converts_utc_and_fetches_local_day_end(tmp_path, monkeypatch):
    client = NOAAClient(token="test", request_delay_sec=0, chunk_months=False)
    pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-07-01 23:00"]),
        "temp_f": [0.0],
    }).to_parquet(tmp_path / "wx_USW00014739_2024-07-01_2024-07-01.parquet", index=False)

    def fail_lcd(*args):
        raise RuntimeError("LCD unavailable")

    def get(_url, *, params, timeout):
        assert params["stations"] == "72509014739"
        assert params["startDate"] == "2024-07-01T00:00:00Z"
        assert params["endDate"] == "2024-07-02T23:59:59Z"
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: [{"DATE": "2024-07-02T03:54:00", "TMP": "+0200,1"}],
        )

    monkeypatch.setattr(client, "_fetch_lcd_year", fail_lcd)
    monkeypatch.setattr(client.session, "get", get)
    wx = client.fetch_hourly_temp_f(
        "USW00014739",
        "2024-07-01",
        "2024-07-01",
        tmp_path,
        reporting_timezone="America/New_York",
        lcd_timezone="America/New_York",
    )

    assert wx["timestamp"].tolist() == [pd.Timestamp("2024-07-01 23:00")]
    assert wx["temp_f"].tolist() == [68.0]
