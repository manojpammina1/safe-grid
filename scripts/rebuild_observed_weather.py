"""Validate the approved stations against the existing development calendar."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from safegrid.data.holdout import read_development
from safegrid.data.noaa import (
    BA_STATION_WBAN,
    PROPOSED_BA_STATION_WBAN,
    NOAAClient,
    join_weather_to_load,
)

ROOT = Path(__file__).resolve().parents[1]


def rebuild(output: Path, report_path: Path) -> None:
    if output.exists() or report_path.exists():
        raise FileExistsError("Use unused weather output paths")
    cfg = OmegaConf.load(ROOT / "configs/data/eia930_v5.yaml")
    frame = read_development(
        ROOT / str(cfg.output_path),
        ["timestamp", "ba_id", "split", "forecast_origin_utc", "local_timestamp"],
    )
    stations = dict(BA_STATION_WBAN)
    if cfg.noaa_enable_proposed_stations:
        stations.update(PROPOSED_BA_STATION_WBAN)
    cache = ROOT / "data/raw/noaa"
    jobs = {(stations[ba], year) for ba in frame["ba_id"].unique() for year in (2022, 2023, 2024)}

    def fetch(job):
        wban, year = job
        client = NOAAClient(request_delay_sec=0.3)
        result = client._fetch_lcd_year(f"USW000{wban}", year, cache, True)
        return wban, year, len(result)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for wban, year, count in pool.map(fetch, sorted(jobs)):
            print(f"Cached {wban} {year} with {count} UTC observations", flush=True)

    coverage = {}
    errors = {}
    joined = []
    for ba, sub in frame.groupby("ba_id"):
        try:
            result = join_weather_to_load(
                sub.assign(timestamp_utc=sub["timestamp"]),
                request_delay_sec=0,
                enable_proposed_stations=bool(cfg.noaa_enable_proposed_stations),
                coverage_report=coverage,
            )
            joined.append(result)
            print(f"{ba} passed with {coverage[ba]['missing_pct']:.3f}% unmatched", flush=True)
        except (ValueError, RuntimeError) as exc:
            errors[ba] = str(exc)
            print(f"{ba} failed with {exc}", flush=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "approval_date": "2026-11-10",
        "development_years": [2022, 2023, 2024],
        "per_ba": coverage,
        "errors": errors,
    }
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    if errors:
        raise ValueError(f"Observed-weather prerequisite failed for {', '.join(errors)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    weather = pd.concat(joined, ignore_index=True).drop(columns="timestamp_utc")
    weather.to_parquet(output, index=False)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "data/processed/eia930_v5_weather_approved.parquet"
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "data/processed/eia930_v5_weather_approved_coverage.json",
    )
    args = parser.parse_args()
    rebuild(args.out, args.report)
