"""Build an authorized split with the unchanged development feature functions."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from pandas.tseries.holiday import USFederalHolidayCalendar

from safegrid.data.eia930_bulk import _md5, read_balance_csv
from safegrid.data.eia930_v5 import calendar_features, utc_calendar
from safegrid.data.holdout import require_holdout_authorization
from safegrid.data.hrrr import fetch_origin, station_locations
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.data.scoring_weather import join_scoring_weather
from safegrid.evaluation.frozen_models import file_sha256, verify_registered_inputs
from safegrid.features.temporal import add_temporal_features

ROOT = Path(__file__).resolve().parents[1]


def authorize(args):
    require_holdout_authorization(
        args.split, prereg=args.prereg, freeze=args.freeze, h1_receipt=args.h1_receipt
    )
    return yaml.safe_load(args.prereg.read_text())


def build_calendar(args, protocol):
    verify_registered_inputs(ROOT, protocol)
    folder = args.output
    output = folder / "calendar.parquet"
    if output.is_file():
        receipt = json.loads((folder / "calendar_receipt.json").read_text())
        assert receipt["prereg_sha256"] == file_sha256(args.prereg)
        assert receipt["sha256"] == file_sha256(output)
        return output
    folder.mkdir(parents=True, exist_ok=True)
    access = folder / "target_access.json"
    if not access.exists():
        with access.open("x", encoding="utf-8") as handle:
            json.dump(
                {
                    "split": args.split,
                    "status": "authorized_data_preparation_started",
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "prereg_sha256": file_sha256(args.prereg),
                    "approval_sha256": file_sha256(args.freeze),
                    "code_commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], text=True
                    ).strip(),
                    "selection": "frozen; no target-based model selection is permitted",
                },
                handle,
                indent=2,
            )
    end = protocol["splits"][args.split][1]
    frames = []
    for half, expected in sorted(protocol["archive"]["md5"].items()):
        if int(half[:4]) > int(end[:4]):
            continue
        archive = ROOT / "data/raw/eia930/zenodo-23856424" / f"eia930-{half}.zip"
        if _md5(archive) != expected:
            raise ValueError(f"Pinned archive checksum mismatch: {archive}")
        frames.append(read_balance_csv(archive, protocol["bas"]))
        print(json.dumps({"archive_read": half, "split": args.split}), flush=True)
    raw = pd.concat(frames, ignore_index=True)
    raw["demand"] = raw.demand.where(raw.demand.gt(0))
    parts = []
    for ba in protocol["bas"]:
        zone = BA_REPORTING_TIMEZONE[ba]
        frame = calendar_features(
            raw.loc[raw.ba_id == ba],
            utc_calendar("2022-01-01", end, zone),
            zone,
            publication_lag_hours=protocol["task"]["publication_delay_hours_after_interval_end"],
        )
        frame["ba_id"] = ba
        parts.append(frame.reset_index())
    data = add_temporal_features(pd.concat(parts, ignore_index=True), ts_col="local_timestamp")
    holidays = USFederalHolidayCalendar().holidays(start="2022-01-01", end=end)
    days = data.local_timestamp.dt.normalize()
    data["is_holiday"] = days.isin(holidays).astype(int)
    data["split"] = ""
    for split, (first, last) in protocol["splits"].items():
        if split == "H2" and args.split == "H1":
            continue
        data.loc[days.between(first, last), "split"] = split
    data = data.loc[data.split.ne("")].copy()
    development = pd.read_parquet(ROOT / "data/processed/eia930_v5_t0_development.parquet")
    actual = data.loc[data.split.isin(["train", "val"]), development.columns]
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True), development.reset_index(drop=True), check_exact=True
    )
    if set(data.ba_id) != set(protocol["bas"]):
        raise ValueError("Registered cohort changed")
    data.to_parquet(output, index=False)
    receipt = {
        "prereg_sha256": file_sha256(args.prereg),
        "sha256": file_sha256(output),
        "development_exactly_reproduced": True,
        "rows": data.split.value_counts().to_dict(),
        "target_missing": data.demand.isna().groupby(data.split).sum().to_dict(),
        "split": args.split,
    }
    (folder / "calendar_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)
    return output


def build_weather(args, protocol):
    """Weather is exogenous; this operation never reads the load calendar."""
    first, last = protocol["splits"][args.split]
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "hrrr.parquet"
    locations = station_locations(ROOT, protocol["bas"])
    grid = json.loads((ROOT / "data/raw/hrrr/grid_locations.json").read_text())
    start = pd.Timestamp(first) - pd.Timedelta(days=1)
    end = pd.Timestamp(last) - pd.Timedelta(days=1)
    days = pd.date_range(start, end).strftime("%Y%m%d").tolist()
    if not output.exists():
        # Do not mistake a blocked worker network for missing archive observations.
        import requests

        probe = requests.get(
            "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"
            f"hrrr.{days[0]}/conus/hrrr.t12z.wrfsfcf18.grib2.idx",
            timeout=35,
        )
        probe.raise_for_status()
        reports = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(fetch_origin, day, ROOT, locations, grid, args.retry_missing): day
                for day in days
            }
            for number, future in enumerate(as_completed(futures), 1):
                report = future.result()
                reports.append(report)
                if number % 10 == 0 or report["missing_bas"] or number == len(days):
                    print(
                        json.dumps(
                            {
                                "weather_completed": number,
                                "total": len(days),
                                "day": report["day"],
                                "fallback": report["fallback_bas"],
                                "missing": report["missing_bas"],
                            }
                        ),
                        flush=True,
                    )
        coverage = {
            ba: {
                "origins": len(reports),
                "fallback_origins": sum(ba in r["fallback_bas"] for r in reports),
                "missing_origins": sum(ba in r["missing_bas"] for r in reports),
            }
            for ba in protocol["bas"]
        }
        (folder / "hrrr_coverage.json").write_text(json.dumps(coverage, indent=2))
        if any(row["missing_origins"] / row["origins"] > 0.02 for row in coverage.values()):
            raise ValueError(
                "HRRR exceeds registered 2% missing-origin limit; author review required"
            )
        frames = [pd.read_parquet(ROOT / f"data/raw/hrrr/points/{day}.parquet") for day in days]
        pd.concat(frames, ignore_index=True).to_parquet(output, index=False)
    build_observed_weather(args, protocol)


def build_observed_weather(args, protocol):
    """Fetch the registered oracle observations independently of the HRRR queue."""
    first, last = protocol["splits"][args.split]
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    observed_path = folder / "observed_weather.parquet"
    if not observed_path.exists():
        parts = []
        for ba in protocol["bas"]:
            calendar = utc_calendar(first, last, BA_REPORTING_TIMEZONE[ba])
            parts.append(
                pd.DataFrame({"timestamp": calendar, "timestamp_utc": calendar, "ba_id": ba})
            )
        coverage = {}
        weather = join_scoring_weather(
            pd.concat(parts, ignore_index=True),
            enable_proposed_stations=True,
            allow_proxy_fallback=False,
            request_delay_sec=0,
            coverage_report=coverage,
        )
        weather[["timestamp", "ba_id", "temp_f"]].to_parquet(observed_path, index=False)
        (folder / "observed_weather_coverage.json").write_text(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["H1", "H2"], required=True)
    parser.add_argument("--operation", choices=["calendar", "weather", "observed"], required=True)
    parser.add_argument("--prereg", type=Path, default=ROOT / "configs/prereg_b.yaml")
    parser.add_argument("--freeze", type=Path, default=ROOT / "configs/freeze_b.json")
    parser.add_argument("--h1-receipt", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retry-missing", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = authorize(args)
    if args.operation == "calendar":
        build_calendar(args, protocol)
    elif args.operation == "observed":
        build_observed_weather(args, protocol)
    else:
        build_weather(args, protocol)
