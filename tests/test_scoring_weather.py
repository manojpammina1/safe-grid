import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from safegrid.data.noaa import _lcd_timestamp_utc
from safegrid.data.scoring_weather import parse_ghcnh_temperature, parse_scoring_lcd


def test_actual_lcdv2_prefix_rows_preserve_literal_utc_instants():
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/noaa/lcdv2_2025_prefix_transition.json").read_text()
    )
    raw = pd.DataFrame(fixture["rows"])
    old = _lcd_timestamp_utc(raw)
    assert old.notna().sum() == 2
    result = parse_scoring_lcd(raw)
    np.testing.assert_array_equal(result.timestamp, pd.to_datetime(raw.expected_utc, utc=True))
    np.testing.assert_array_equal(result.temp_f, raw.HourlyDryBulbTemperature * 1.8 + 32)
    np.testing.assert_array_equal(result.loc[old.notna(), "timestamp"], old.dropna().dt.floor("h"))


def test_new_metar_prefix_retains_month_and_year_utc_rollover_rule():
    # Synthetic observation exercises the same adjacent-date rule as the frozen parser.
    raw = pd.DataFrame(
        {
            "DATE": ["2025-12-31T23:51:00"],
            "REM": ["MET090METAR KPHX 010651Z 00000KT 10SM CLR 10/02 A3000="],
            "HourlyDryBulbTemperature": [10.0],
        }
    )
    result = parse_scoring_lcd(raw)
    assert result.timestamp.iloc[0] == pd.Timestamp("2026-01-01T06:00:00Z")
    assert result.temp_f.iloc[0] == 50.0


def test_ghcnh_supplement_requires_same_station_utc_and_unestimated_good_quality():
    # Synthetic quality cases use the verified GHCNh column names and code meanings.
    raw = pd.DataFrame(
        {
            "STATION": ["USW00013985"] * 4,
            "Year": [2025] * 4,
            "Month": [1] * 4,
            "Day": [1] * 4,
            "Hour": [0, 1, 2, 3],
            "Minute": [52] * 4,
            "temperature": [10.0, 20.0, 30.0, 40.0],
            "temperature_Quality_Code": ["1", "5", "2", "9"],
            "temperature_Measurement_Code": ["", "", "", "E"],
        }
    )
    result = parse_ghcnh_temperature(raw, "USW00013985")
    np.testing.assert_array_equal(result.temp_f, [50.0, 68.0])
    np.testing.assert_array_equal(
        result.timestamp, pd.to_datetime(["2025-01-01T00:00Z", "2025-01-01T01:00Z"])
    )
    with pytest.raises(ValueError, match="approved physical station"):
        parse_ghcnh_temperature(raw, "USW00023183")
