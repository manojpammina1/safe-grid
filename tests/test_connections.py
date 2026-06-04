"""Tests for API connection helpers (mocked — no live calls)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from safegrid.config.connections import check_connections, validate_pipeline_keys
from safegrid.data.noaa import parse_tmp_to_fahrenheit, wban_to_isd_station


def test_wban_to_isd_station():
    assert wban_to_isd_station("94728") == "72503394728"
    assert wban_to_isd_station("72503394728") == "72503394728"


def test_parse_tmp_isd_string():
    assert abs(parse_tmp_to_fahrenheit("+0078,1") - 46.04) < 0.1


def test_validate_bulk_csv_no_keys_required():
    with patch("safegrid.config.connections.get_env", return_value=None):
        report = validate_pipeline_keys(source="bulk_csv", join_weather=True)
    assert report.eia_key_set is False
    assert report.noaa_token_set is False


def test_check_connections_mocked():
    with patch("safegrid.config.connections.get_env") as mock_env:
        mock_env.side_effect = lambda k, *a, **kw: {
            "EIA_API_KEY": "eia-test",
            "NOAA_API_TOKEN": "noaa-test",
        }.get(k)
        with patch("safegrid.config.connections._lcd_probe", return_value=(True, "lcd ok")):
            with patch("safegrid.config.connections._eia_probe", return_value=(True, "eia ok")):
                with patch(
                    "safegrid.config.connections._cdo_token_probe", return_value=(True, "cdo ok")
                ):
                    report = check_connections()
    assert report.lcd_ok is True
    assert report.eia_ok is True
    assert report.noaa_ok is True
    assert report.ok is True
