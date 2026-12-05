"""Reproduce a metadata-only HRRR publication-delay sample (no EIA target access)."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

from safegrid.data.hrrr import BASE_URL, forecast_targets, object_key
from safegrid.data.noaa import BA_REPORTING_TIMEZONE

ROOT = Path(__file__).resolve().parents[1]


def sample_object(item):
    day, cycle, lead = item
    key = object_key(day, cycle, lead)
    url = f"{BASE_URL}/{key}"
    issue = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=cycle)
    row = {
        "date": day,
        "cycle": cycle,
        "lead_h": lead,
        "url": url,
        "issue_time_utc": issue.isoformat(),
        "reason": "",
    }
    try:
        response = requests.head(url, timeout=40)
        row["status"] = response.status_code
        response.raise_for_status()
        modified = parsedate_to_datetime(response.headers["Last-Modified"])
        row.update(
            last_modified_utc=modified.isoformat(),
            delay_hours=(pd.Timestamp(modified) - issue).total_seconds() / 3600,
            size=int(response.headers["Content-Length"]),
        )
    except (requests.RequestException, KeyError, ValueError) as exc:
        row["reason"] = str(exc)
    return row


def main(args):
    if args.out.exists():
        raise FileExistsError("Retain the existing availability evidence; choose a fresh output")
    days = [
        f"{year}{month:02}{day:02}"
        for year in (2024, 2025, 2026)
        for month in range(1, 11 if year == 2026 else 13)
        for day in (1, 15)
    ]
    items = [(day, cycle, lead) for day in days for cycle in (12, 6) for lead in (12, 24, 36)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        frame = pd.DataFrame(pool.map(sample_object, items))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    summaries = []
    for cycle, rows in frame[frame.status == 200].groupby("cycle"):
        summaries.append(
            {
                "cycle": int(cycle),
                "n": len(rows),
                "median_h": float(rows.delay_hours.median()),
                "p99_h": float(rows.delay_hours.quantile(0.99)),
            }
        )
    cutoffs = {}
    for ba in BA_REPORTING_TIMEZONE:
        margins = [
            (
                forecast_targets(str(row.date), ba, 12)[0] - pd.Timestamp(row.last_modified_utc)
            ).total_seconds()
            / 3600
            for row in frame[(frame.cycle == 12) & (frame.status == 200)].itertuples()
        ]
        cutoffs[ba] = {
            "late_files": sum(value < 0 for value in margins),
            "minimum_margin_h": min(margins) if margins else None,
        }
    report = {
        "cycles": summaries,
        "ba_cutoffs_12z": cutoffs,
        "failed_requests": int((frame.status != 200).sum()),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "data/raw/hrrr/availability_2024_2026.csv"
    )
    parser.add_argument("--workers", type=int, default=12)
    main(parser.parse_args())
