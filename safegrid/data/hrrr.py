"""Forecast-time-valid HRRR point temperatures from anonymous NOAA S3 objects."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from safegrid.data.eia930_v5 import utc_calendar
from safegrid.data.noaa import (
    BA_REPORTING_TIMEZONE,
    BA_STATION_WBAN,
    PROPOSED_BA_STATION_WBAN,
)

BASE_URL = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
_HTTP = threading.local()


def object_key(day: str, cycle: int, lead: int) -> str:
    return f"hrrr.{day}/conus/hrrr.t{cycle:02}z.wrfsfcf{lead:02}.grib2"


def temperature_range(index: str) -> tuple[int, int]:
    lines = index.splitlines()
    position = next((i for i, row in enumerate(lines) if ":TMP:2 m above ground:" in row), None)
    if position is None or position + 1 >= len(lines):
        raise ValueError("Index has no bounded TMP field at 2 m")
    return int(lines[position].split(":")[1]), int(lines[position + 1].split(":")[1]) - 1


def station_locations(root: Path, bas: list[str]) -> dict:
    inventory = pd.read_csv(root / "data/raw/noaa/isd-history-approved-20261110.csv", dtype=str)
    mappings = {**BA_STATION_WBAN, **PROPOSED_BA_STATION_WBAN}
    result = {}
    for ba in bas:
        wban = mappings[ba]
        rows = inventory[(inventory["WBAN"] == wban) & (inventory["USAF"] != "999999")]
        rows = rows.dropna(subset=["LAT", "LON"]).sort_values("END")
        if rows.empty:
            raise ValueError(f"UNKNOWN verified coordinates for {ba}/{wban}")
        row = rows.iloc[-1]
        result[ba] = {
            "station_id": f"USW000{wban}",
            "name": row["STATION NAME"],
            "latitude": float(row["LAT"]),
            "longitude": float(row["LON"]),
        }
    return result


def request_field(day: str, cycle: int, lead: int, session=None) -> tuple[bytes, dict]:
    if session is None:
        if not hasattr(_HTTP, "session"):
            _HTTP.session = requests.Session()
        session = _HTTP.session
    client = session
    key = object_key(day, cycle, lead)
    url = f"{BASE_URL}/{key}"
    last_error = None
    for attempt in range(3):
        try:
            index = client.get(url + ".idx", timeout=35)
            index.raise_for_status()
            first, last = temperature_range(index.text)
            response = client.get(
                url, headers={"Range": f"bytes={first}-{last}"}, timeout=60, stream=True
            )
            with response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError(f"S3 did not honor the byte range for {key}")
                content = response.content
                if len(content) != last - first + 1:
                    raise ValueError(f"Incomplete temperature message for {key}")
                modified = parsedate_to_datetime(response.headers["Last-Modified"])
            return content, {
                "key": key,
                "bytes": len(content),
                "md5": hashlib.md5(content).hexdigest(),
                "last_modified_utc": modified.isoformat(),
                "first_byte": first,
                "last_byte": last,
            }
        except (requests.RequestException, ValueError, KeyError) as exc:
            last_error = exc
            if isinstance(exc, requests.HTTPError) and exc.response.status_code == 404:
                break
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"HRRR {key}: {last_error}")


def decode_points(content: bytes, locations: dict, grid: dict | None = None) -> tuple[dict, dict]:
    import eccodes as ec

    handle = ec.codes_new_from_message(content)
    try:
        if ec.codes_get(handle, "shortName") != "2t" or ec.codes_get(handle, "level") != 2:
            raise ValueError("The decoded message is not 2 m temperature")
        digest = ec.codes_get(handle, "md5GridSection")
        if grid is None:
            points = {}
            for ba, station in locations.items():
                nearest = ec.codes_grib_find_nearest(
                    handle, station["latitude"], station["longitude"], npoints=1
                )[0]
                points[ba] = {
                    "index": nearest["index"],
                    "latitude": nearest["lat"],
                    "longitude": nearest["lon"],
                    "distance_km": nearest["distance"],
                }
            grid = {"md5_grid_section": digest, "points": points}
        elif digest != grid["md5_grid_section"]:
            raise ValueError("HRRR grid geometry changed; rebuild nearest-point indices")
        bas = list(locations)
        indexes = [grid["points"][ba]["index"] for ba in bas]
        values = ec.codes_get_elements(handle, "values", indexes)
        fahrenheit = (np.asarray(values) - 273.15) * 9 / 5 + 32
        if not np.isfinite(fahrenheit).all():
            raise ValueError("HRRR contains an invalid point temperature")
        return dict(zip(bas, fahrenheit.tolist(), strict=True)), grid
    finally:
        ec.codes_release(handle)


def forecast_targets(day: str, ba: str, cycle: int) -> tuple[pd.Timestamp, pd.Timestamp, list]:
    source_day = pd.Timestamp(day)
    target_day = source_day + pd.Timedelta(days=1)
    local_day = target_day.strftime("%Y-%m-%d")
    targets = utc_calendar(local_day, local_day, BA_REPORTING_TIMEZONE[ba])
    origin = targets[0]
    issue = source_day.tz_localize("UTC") + pd.Timedelta(hours=cycle)
    leads = [(target, int((target - issue).total_seconds() / 3600)) for target in targets]
    return origin, issue, leads


def fetch_origin(day: str, root: Path, locations: dict, grid: dict, retry_missing=False) -> dict:
    cache = root / "data/raw/hrrr/points"
    cache.mkdir(parents=True, exist_ok=True)
    dest, log_path = cache / f"{day}.parquet", cache / f"{day}.json"
    if dest.is_file() and log_path.is_file():
        prior = json.loads(log_path.read_text())
        if not retry_missing or not prior["missing_bas"]:
            return prior
    fields = {}
    file_logs = {}
    errors = {}

    def fetch(item):
        cycle, lead = item
        if lead < 0 or lead > 48:
            return item, None, f"Lead {lead} exceeds the documented 48-hour cycle"
        try:
            content, metadata = request_field(day, cycle, lead)
            values, _ = decode_points(content, locations, grid)
            return item, (values, metadata), None
        except RuntimeError as exc:
            return item, None, str(exc)

    def obtain(cycle, bas):
        required = {(cycle, lead) for ba in bas for _, lead in forecast_targets(day, ba, cycle)[2]}
        todo = sorted(required - fields.keys())
        with ThreadPoolExecutor(max_workers=4) as pool:
            for item, result, error in pool.map(fetch, todo):
                fields[item] = result
                if result is not None:
                    file_logs[result[1]["key"]] = result[1]
                else:
                    errors[f"{item[0]}_{item[1]}"] = error

    def usable(ba, cycle):
        origin, issue, targets = forecast_targets(day, ba, cycle)
        return issue <= origin and all(
            fields.get((cycle, lead)) is not None
            and pd.Timestamp(fields[(cycle, lead)][1]["last_modified_utc"]) <= origin
            for _, lead in targets
        )

    obtain(12, locations)
    fallback = [ba for ba in locations if not usable(ba, 12)]
    if fallback:
        obtain(6, fallback)
    rows = []
    missing = []
    used_fallback = []
    for ba in locations:
        cycle = 12 if usable(ba, 12) else 6
        if not usable(ba, cycle):
            missing.append(ba)
            continue
        if cycle == 6:
            used_fallback.append(ba)
        origin, issue, targets = forecast_targets(day, ba, cycle)
        for valid, lead in targets:
            values, metadata = fields[(cycle, lead)]
            rows.append(
                {
                    "ba_id": ba,
                    "station_id": locations[ba]["station_id"],
                    "origin_utc": origin,
                    "issue_time_utc": issue,
                    "valid_time_utc": valid,
                    "lead_h": lead,
                    "temp_fcst_f": values[ba],
                    "last_modified_utc": pd.Timestamp(metadata["last_modified_utc"]),
                    "cycle": cycle,
                }
            )
    report = {
        "day": day,
        "missing_bas": missing,
        "fallback_bas": used_fallback,
        "files": file_logs,
        "errors": errors,
        "rows": len(rows),
    }
    pd.DataFrame(rows).to_parquet(dest, index=False)
    log_path.write_text(json.dumps(report, indent=2))
    return report
