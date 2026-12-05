"""Resume development HRRR point extraction from the NOAA S3 archive."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from safegrid.data.hrrr import decode_points, fetch_origin, request_field, station_locations

ROOT = Path(__file__).resolve().parents[1]


def main(args) -> None:
    if args.end > "2024-12-30":
        raise PermissionError("Development HRRR targets end on local 2024-12-31")
    if args.out.exists():
        raise FileExistsError("Choose an unused HRRR output path")
    cfg = OmegaConf.load(ROOT / "configs/data/eia930_v5.yaml")
    locations = station_locations(ROOT, list(cfg.bas))
    folder = ROOT / "data/raw/hrrr"
    folder.mkdir(parents=True, exist_ok=True)
    grid_file = folder / "grid_locations.json"
    if grid_file.is_file():
        grid = json.loads(grid_file.read_text())
    else:
        content, _ = request_field("20240401", 12, 18)
        _, grid = decode_points(content, locations)
        grid_file.write_text(json.dumps(grid, indent=2))
    (folder / "stations.json").write_text(json.dumps(locations, indent=2))
    days = pd.date_range(args.start, args.end, freq="D").strftime("%Y%m%d").tolist()

    def fetch(day):
        return fetch_origin(day, ROOT, locations, grid, retry_missing=args.retry_missing)

    reports = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, day) for day in days]
        for i, future in enumerate(as_completed(futures), start=1):
            report = future.result()
            reports.append(report)
            if i % 10 == 0 or report["missing_bas"] or i == len(days):
                print(
                    json.dumps(
                        {
                            "completed": i,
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
            "fallback_origins": sum(ba in report["fallback_bas"] for report in reports),
            "missing_origins": sum(ba in report["missing_bas"] for report in reports),
        }
        for ba in locations
    }
    frames = [pd.read_parquet(folder / "points" / f"{day}.parquet") for day in days]
    combined = pd.concat(frames, ignore_index=True)
    destination = args.out
    destination.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(destination, index=False)
    (destination.with_suffix(".coverage.json")).write_text(json.dumps(coverage, indent=2))
    print(destination, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2022-01-07")
    parser.add_argument("--end", default="2024-12-30")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retry-missing", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "data/processed/eia930_v5_hrrr_forecasts.parquet"
    )
    main(parser.parse_args())
