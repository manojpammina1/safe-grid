import numpy as np
import pandas as pd
import pytest

from safegrid.data.hrrr import decode_points, forecast_targets, object_key, temperature_range


def test_temperature_byte_range_is_bounded_by_the_next_message():
    index = (
        "1:0:d=2024040112:OTHER:surface:18 hour fcst:\n"
        "2:100:d=2024040112:TMP:2 m above ground:18 hour fcst:\n"
        "3:250:d=2024040112:OTHER:surface:18 hour fcst:\n"
    )
    assert temperature_range(index) == (100, 249)
    assert object_key("20240401", 12, 18) == "hrrr.20240401/conus/hrrr.t12z.wrfsfcf18.grib2"
    with pytest.raises(ValueError, match="bounded TMP"):
        temperature_range("1:0:d=x:TMP:2 m above ground:")


@pytest.mark.parametrize("ba", ["MISO", "AZPS", "NYIS", "BPAT"])
@pytest.mark.parametrize("day", ["20240309", "20241102"])
def test_hrrr_targets_are_valid_across_both_dst_transitions(ba, day):
    origin, issue, targets = forecast_targets(day, ba, 12)
    assert issue <= origin
    assert 23 <= len(targets) <= 25
    for valid, lead in targets:
        assert valid == issue + pd.Timedelta(hours=lead)
        assert 0 <= lead <= 48
        assert valid >= origin
    _, earlier, fallback = forecast_targets(day, ba, 6)
    assert earlier < issue
    assert [valid for valid, _ in fallback] == [valid for valid, _ in targets]


def test_checked_in_grib_decodes_only_verified_temperature(tmp_path, monkeypatch):
    # This test uses a fake ecCodes API so normal unit tests need no weather archive.
    import sys
    from types import SimpleNamespace

    released = []
    fake = SimpleNamespace(
        codes_new_from_message=lambda content: content,
        codes_get=lambda h, key: {"shortName": "2t", "level": 2, "md5GridSection": "grid"}[key],
        codes_get_elements=lambda h, key, indexes: np.array([273.15, 283.15])[indexes],
        codes_release=lambda h: released.append(h),
    )
    monkeypatch.setitem(sys.modules, "eccodes", fake)
    grid = {"md5_grid_section": "grid", "points": {"A": {"index": 0}, "B": {"index": 1}}}
    values, _ = decode_points(b"fake", {"A": {}, "B": {}}, grid)
    assert values == pytest.approx({"A": 32.0, "B": 50.0})
    with pytest.raises(ValueError, match="geometry changed"):
        decode_points(b"fake", {"A": {}}, {**grid, "md5_grid_section": "other"})
    assert len(released) == 2
