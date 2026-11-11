"""Offline regressions for NOAA's source-specific clocks."""

import gzip
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from safegrid.data.eia930_bulk import BA_COL, LOCAL_TIME_COL, _normalize_balance_chunk
from safegrid.data.noaa import (
    BA_REPORTING_TIMEZONE,
    NOAAClient,
    join_weather_to_load,
    parse_isd_hourly_temperature,
)

FIXTURES = Path(__file__).parent / "data"


def test_archived_isd_temperature_uses_utc_and_quality_flags():
    raw = (FIXTURES / "isd_tampa_2024.txt").read_bytes()
    parsed = parse_isd_hourly_temperature(gzip.compress(raw))
    assert parsed.loc[0, "timestamp"] == pd.Timestamp("2024-01-01T00:00Z")
    assert parsed.loc[0, "temp_f"] == pytest.approx(60.08)
    assert pd.Timestamp("2024-02-05T00:00Z") in set(parsed["timestamp"])
    bad_row = raw.splitlines()[0]
    flagged = bad_row[:92] + b"3" + bad_row[93:]
    assert parse_isd_hourly_temperature(gzip.compress(flagged)).empty


def test_proposed_station_stays_disabled_and_proxy_is_rejected():
    load = pd.DataFrame({"ba_id": ["BPAT"], "timestamp": [pd.Timestamp("2024-01-01")]})
    with pytest.raises(ValueError, match="No active NOAA station.*BPAT"):
        join_weather_to_load(load)
    with pytest.raises(ValueError, match="Synthetic weather is prohibited"):
        join_weather_to_load(load, allow_proxy_fallback=True)


def test_exact_utc_weather_interval_stays_in_the_source_civil_year(tmp_path, monkeypatch):
    client = NOAAClient(token="test", request_delay_sec=0)
    requested_years = []
    expected = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-12-31T23:00Z", "2025-01-01T00:00Z"]),
        "temp_f": [30.0, 31.0],
    })

    def year(ghcn, value, cache, as_utc):
        assert ghcn == "USW00013881" and as_utc
        requested_years.append(value)
        return expected.copy()

    monkeypatch.setattr(client, "_fetch_lcd_year", year)
    actual = client.fetch_hourly_temp_f(
        "USW00013881", "2024-12-31T23:00:00", "2025-01-01T00:00:00", tmp_path,
        reporting_timezone="America/New_York", lcd_timezone="America/New_York", as_utc=True,
    )
    assert requested_years == [2024]
    pd.testing.assert_frame_equal(actual, expected)


def test_weather_build_fails_on_low_coverage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NOAA_API_TOKEN", "test")
    ts = pd.date_range("2024-01-01", periods=10, freq="h")
    load = pd.DataFrame({"ba_id": "PJM", "timestamp": ts})
    wx = pd.DataFrame({"timestamp": ts[1:], "temp_f": 30.0})
    monkeypatch.setattr(NOAAClient, "fetch_hourly_temp_f", lambda *args, **kwargs: wx)
    with pytest.raises(ValueError, match="PJM.*10.00% missing weather"):
        join_weather_to_load(load, request_delay_sec=0)


@pytest.mark.parametrize("ba", ["MISO", "AZPS", "ISNE", "SOCO", "PACE"])
def test_real_dst_rows_join_on_the_metar_utc_instant(ba, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NOAA_API_TOKEN", "test")
    raw_load = pd.read_csv(FIXTURES / "eia930_2024_dst.csv").loc[lambda f: f[BA_COL] == ba]
    raw_weather = pd.read_csv(FIXTURES / "lcd_2024_dst.csv").loc[lambda f: f["ba_id"] == ba]
    load = _normalize_balance_chunk(raw_load)

    utc_ending = load["timestamp_utc"] + pd.Timedelta(hours=1)
    reported_local = pd.to_datetime(raw_load[LOCAL_TIME_COL], format="%m/%d/%Y %I:%M:%S %p")
    localized_end = utc_ending.dt.tz_convert(BA_REPORTING_TIMEZONE[ba]).dt.tz_localize(None)
    pd.testing.assert_series_equal(localized_end, reported_local, check_names=False)

    token = raw_weather["REM"].str.extract(r"\b(\d{6})Z\b", expand=False)
    metar_hour = pd.to_datetime(
        raw_weather["DATE"].str[:7] + "-" + token.str[:2] + "T" + token.str[2:4] + ":00:00Z",
        utc=True,
    )
    expected = pd.Series(
        raw_weather["HourlyDryBulbTemperature"].to_numpy() * 9 / 5 + 32, index=metar_hour
    )

    def get(_session, url, *, timeout):
        assert f"/LCD_{raw_weather['STATION'].iloc[0]}_2024.csv" in url
        return SimpleNamespace(
            raise_for_status=lambda: None, content=raw_weather.to_csv(index=False).encode()
        )

    monkeypatch.setattr(requests.Session, "get", get)
    actual = join_weather_to_load(
        load, ba_station_map={ba: raw_weather["STATION"].iloc[0][-5:]},
        request_delay_sec=0, allow_proxy_fallback=False,
    )
    assert len(actual) == 8 and actual["timestamp_utc"].is_unique
    assert set(actual["timestamp_utc"]) == set(metar_hour)
    np.testing.assert_allclose(
        actual["temp_f"], actual["timestamp_utc"].map(expected), rtol=0, atol=1e-9
    )
    if ba == "ISNE":
        assert actual["timestamp"].duplicated().any()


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
