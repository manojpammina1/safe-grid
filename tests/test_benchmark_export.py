import numpy as np
import pandas as pd
import pytest

from safegrid.benchmark.export import (
    checksum_manifest,
    cold_normalization,
    full_normalization,
    released_origins,
    write_json,
    write_parquet,
)


def test_release_files_and_checksums_are_deterministic_across_destinations(tmp_path):
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T01:00Z"]),
            "value": [1.0, np.nan],
        }
    )
    manifests = []
    for name in ["first", "second"]:
        root = tmp_path / name
        write_json(root / "protocol.json", {"b": 2, "a": 1})
        write_parquet(root / "data.parquet", frame)
        manifests.append(checksum_manifest(root))
    assert manifests[0] == manifests[1]


def test_history_normalization_uses_only_legal_target_history_and_window_warmup():
    dates = pd.date_range("2025-01-01", periods=24 * 40, freq="h", tz="UTC")
    raw = pd.DataFrame({"timestamp": dates, "demand": 1000.0 + np.arange(len(dates))})
    common = raw.assign(forecast_origin_utc=dates.floor("D"))
    result = cold_normalization(raw, common, "A", "2025-02-01", 30, "UTC")
    assert result["available_history_hours"] == 719
    assert result["fitted_target_rows"] == 551
    assert result["mean_history_load"] == 1383.0
    assert result["seasonal_history_mae"] == 168.0
    changed = raw.copy()
    changed.loc[changed.timestamp > pd.Timestamp("2025-01-31T22:00Z"), "demand"] = 999999.0
    assert cold_normalization(changed, common, "A", "2025-02-01", 30, "UTC") == result


def test_full_normalization_ignores_validation_targets():
    frame = pd.DataFrame(
        {
            "ba_id": ["A"] * 3,
            "split": ["train", "train", "val"],
            "demand": [100.0, 200.0, 999999.0],
            "demand_lag_168": [90.0, 160.0, 0.0],
        }
    )
    assert full_normalization(frame, {"A": "UTC"}) == {
        "A": {"mean_training_load": 150.0, "seasonal_training_mae": 25.0, "timezone": "UTC"}
    }


def test_origin_export_preserves_23_and_25_hour_days():
    parts = []
    for day in ["2024-03-10", "2024-11-03"]:
        local = pd.Timestamp(day)
        first = local.tz_localize("America/New_York").tz_convert("UTC")
        stop = (local + pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC")
        parts.append(
            pd.DataFrame(
                {
                    "ba_id": "A",
                    "origin_utc": first,
                    "target_utc": pd.date_range(first, stop, freq="h", inclusive="left"),
                }
            )
        )
    result = released_origins(pd.concat(parts, ignore_index=True))
    assert [len(v) for v in result.target_timestamps_utc] == [23, 25]
    assert (result.origin_utc - result.latest_demand_timestamp_utc).eq(pd.Timedelta(hours=2)).all()


def test_complete_benchmark_export_cannot_open_sealed_h2(tmp_path, monkeypatch):
    import hashlib
    import json

    from scripts import export_benchmark

    folder = tmp_path / "configs"
    folder.mkdir()
    prereg = folder / "prereg_b.yaml"
    prereg.write_text("study: toy\n")
    (folder / "freeze_b.json").write_text(
        json.dumps(
            {"approved": True, "prereg_sha256": hashlib.sha256(prereg.read_bytes()).hexdigest()}
        )
    )
    monkeypatch.setattr(export_benchmark, "ROOT", tmp_path)
    with pytest.raises(PermissionError, match="H1 is complete"):
        export_benchmark.Release(tmp_path / "release", False)
    assert not (tmp_path / "release").exists()


def test_archive_is_portable_and_rejects_modified_release_before_writing(tmp_path):
    from zipfile import ZipFile

    from safegrid.benchmark.archive import package_candidate

    root = tmp_path / "candidate"
    write_json(root / "protocol.json", {"units": "MW"})
    checksum_manifest(root)
    a = package_candidate(root, tmp_path / "a.zip")
    b = package_candidate(root, tmp_path / "b.zip")
    assert a["archive_sha256"] == b["archive_sha256"]
    with ZipFile(tmp_path / "a.zip") as archive:
        assert archive.namelist() == ["CHECKSUMS.sha256", "protocol.json"]
        assert archive.testzip() is None
    (root / "protocol.json").write_text("altered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        package_candidate(root, tmp_path / "bad.zip")
    assert not (tmp_path / "bad.zip").exists()
