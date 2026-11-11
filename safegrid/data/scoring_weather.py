"""LCDv2 scoring extraction supporting NOAA's length-prefixed METAR remarks.

The approved development parser and source files remain unchanged. This wrapper
normalizes the new METnnnMETAR prefix before calling the frozen UTC parser.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from safegrid.data.noaa import (
    BA_REPORTING_TIMEZONE,
    BA_STATION_WBAN,
    LCD_TEMP_COL,
    LCD_TIMEZONE_BY_WBAN,
    LCD_V2_URL,
    PROPOSED_BA_STATION_WBAN,
    NOAAClient,
    _lcd_timestamp_utc,
    log_progress,
    logger,
)


def parse_scoring_lcd(raw):
    """Decode real METAR UTC times; LCDv2 dry-bulb values are Celsius."""
    raw = raw.copy()
    raw["REM"] = raw.REM.astype("string").str.replace(
        r"(MET\d{3})(?=(?:METAR|SPECI)\s)", r"\1 ", regex=True
    )
    raw["timestamp"] = _lcd_timestamp_utc(raw)
    raw["temp_f"] = pd.to_numeric(raw[LCD_TEMP_COL], errors="coerce") * 9.0 / 5.0 + 32.0
    result = raw.dropna(subset=["timestamp", "temp_f"])[["timestamp", "temp_f"]].copy()
    result["timestamp"] = result.timestamp.dt.floor("h")
    return result.drop_duplicates("timestamp")


def parse_ghcnh_temperature(raw, ghcn_id):
    """GHCNh explicitly supplies UTC components and Celsius temperatures."""
    if not raw.STATION.astype(str).eq(ghcn_id).all():
        raise ValueError("GHCNh station differs from the approved physical station")
    quality = raw.temperature_Quality_Code.fillna("").astype(str)
    measurement = raw.temperature_Measurement_Code.fillna("").astype(str)
    # Retain legacy passing QC codes; reject failed/unknown flags and estimates.
    valid = quality.isin(["", "0", "1", "4", "5", "9"]) & ~measurement.str.contains("E")
    fields = raw[["Year", "Month", "Day", "Hour", "Minute"]].rename(columns=str.lower)
    timestamp = pd.to_datetime(fields, utc=True, errors="coerce")
    result = pd.DataFrame(
        {
            "timestamp": timestamp,
            "temp_f": pd.to_numeric(raw.temperature, errors="coerce") * 1.8 + 32,
        }
    )
    result = result.loc[valid].dropna().sort_values("timestamp")
    result["timestamp"] = result.timestamp.dt.floor("h")
    return result.drop_duplicates("timestamp")


class ScoringNOAAClient(NOAAClient):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        retry = Retry(
            total=3,
            connect=3,
            read=3,
            status=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        self.session.mount("https://www.ncei.noaa.gov", HTTPAdapter(max_retries=retry))

    def _fetch_isd_year(self, wban, year, cache_dir):
        # GHCNh is NOAA's successor to ISD, at the same approved GHCN station.
        try:
            legacy = super()._fetch_isd_year(wban, year, cache_dir)
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:
                raise
            legacy = pd.DataFrame(columns=["timestamp", "temp_f"])
        ghcn_id = f"USW000{wban}"
        folder = Path("data/raw/noaa/scoring_v2")
        path = folder / f"GHCNh_{ghcn_id}_{year}.psv"
        metadata = path.with_suffix(".source.json")
        if not path.is_file():
            url = (
                "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/"
                f"hourly/access/by-year/{year}/psv/GHCNh_{ghcn_id}_{year}.psv"
            )
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            path.write_bytes(response.content)
            metadata.write_text(
                json.dumps(
                    {
                        "url": url,
                        "sha256": hashlib.sha256(response.content).hexdigest(),
                        "bytes": len(response.content),
                        "last_modified": response.headers.get("Last-Modified"),
                        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                )
            )
        receipt = json.loads(metadata.read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
            raise ValueError("GHCNh source checksum mismatch")
        columns = [
            "STATION",
            "Year",
            "Month",
            "Day",
            "Hour",
            "Minute",
            "temperature",
            "temperature_Quality_Code",
            "temperature_Measurement_Code",
        ]
        raw = pd.read_csv(
            path,
            sep="|",
            usecols=columns,
            dtype={"temperature_Quality_Code": str, "temperature_Measurement_Code": str},
        )
        modern = parse_ghcnh_temperature(raw, ghcn_id)
        print(
            json.dumps(
                {
                    "real_supplement_station": ghcn_id,
                    "year": year,
                    "ghcnh_hours": len(modern),
                    "legacy_hours": len(legacy),
                }
            ),
            flush=True,
        )
        if legacy.empty:
            return modern
        if modern.empty:
            return legacy
        return pd.concat([legacy, modern], ignore_index=True).drop_duplicates("timestamp")

    def fetch_hourly_temp_f(self, station_id, start, end, **kwargs):
        kwargs["cache_dir"] = "data/raw/noaa/scoring_v2"
        return super().fetch_hourly_temp_f(station_id, start, end, **kwargs)

    def _fetch_lcd_year(self, ghcn_id, year, cache_dir, as_utc=False):
        if not as_utc:
            raise ValueError("Scoring observations require proven UTC instants")
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"LCD_{ghcn_id}_{year}.csv"
        metadata = path.with_suffix(".source.json")
        if path.is_file():
            receipt = json.loads(metadata.read_text())
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != receipt["sha256"]:
                raise ValueError("Scoring weather raw-cache checksum mismatch")
        else:
            url = LCD_V2_URL.format(ghcn=ghcn_id, year=year)
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            content = response.content
            path.write_bytes(content)
            metadata.write_text(
                json.dumps(
                    {
                        "url": url,
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "bytes": len(content),
                        "last_modified": response.headers.get("Last-Modified"),
                        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                        "units": "Celsius, per official LCDv2 bulk-file documentation",
                    },
                    indent=2,
                )
            )
        raw = pd.read_csv(
            io.BytesIO(content),
            usecols=lambda c: c in ["STATION", "DATE", "REM", LCD_TEMP_COL],
            low_memory=False,
        )
        if not raw.STATION.astype(str).eq(ghcn_id).all():
            raise ValueError("Scoring station identity differs from the approved GHCN ID")
        result = parse_scoring_lcd(raw)
        print(
            json.dumps(
                {
                    "station": ghcn_id,
                    "year": year,
                    "utc_observations": len(result),
                    "first_utc": str(result.timestamp.min()),
                    "last_utc": str(result.timestamp.max()),
                }
            ),
            flush=True,
        )
        return result


def join_scoring_weather(
    df: pd.DataFrame,
    ba_station_map: dict[str, str] | None = None,
    max_gap_hours: int = 3,
    request_delay_sec: float = 1.0,
    chunk_months: bool = True,
    allow_proxy_fallback: bool = False,
    *,
    enable_proposed_stations: bool = False,
    coverage_report: dict | None = None,
) -> pd.DataFrame:
    """Join observed weather and reject inadequate coverage or proxy requests."""
    if allow_proxy_fallback:
        raise ValueError("Synthetic weather is prohibited for EIA-930 builds")
    if not 0 <= max_gap_hours <= 3:
        raise ValueError("Weather gaps may only be forward filled for up to three hours")
    wban_map = dict(BA_STATION_WBAN if ba_station_map is None else ba_station_map)
    if enable_proposed_stations:
        wban_map.update(PROPOSED_BA_STATION_WBAN)
    bas = sorted(df["ba_id"].unique())
    unmapped = [ba for ba in bas if ba not in wban_map or ba not in BA_REPORTING_TIMEZONE]
    if unmapped:
        raise ValueError(f"No active NOAA station or EIA reporting clock for {', '.join(unmapped)}")
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    as_utc = "timestamp_utc" in out.columns
    key = "timestamp_utc" if as_utc else "timestamp"
    if enable_proposed_stations and not as_utc:
        raise ValueError("Proposed NOAA stations require original EIA UTC timestamps")
    if as_utc:
        out[key] = pd.to_datetime(out[key], utc=True)

    client = ScoringNOAAClient(
        request_delay_sec=min(request_delay_sec, 0.5),
        chunk_months=chunk_months,
    )
    temp_frames: list[pd.DataFrame] = []
    join_keys = ["ba_id", key]
    for i, ba in enumerate(bas, start=1):
        log_progress(logger, i, len(bas), f"weather join BA {ba}")
        sub = out.loc[out["ba_id"] == ba, join_keys].drop_duplicates().sort_values(key)
        wban = wban_map[ba]
        ghcn = f"USW000{wban.zfill(5)}"
        reporting_timezone = BA_REPORTING_TIMEZONE[ba]
        start = sub[key].min().tz_localize(None).isoformat()
        end = sub[key].max().tz_localize(None).isoformat()
        wx = client.fetch_hourly_temp_f(
            ghcn,
            start,
            end,
            reporting_timezone=reporting_timezone,
            lcd_timezone=LCD_TIMEZONE_BY_WBAN.get(wban, reporting_timezone),
            as_utc=as_utc,
        )
        observed = sub[key].map(wx.set_index("timestamp")["temp_f"])
        primary_missing = observed.isna()
        if primary_missing.mean() > 0.02 and as_utc:
            years = sorted(sub.loc[primary_missing, key].dt.year.unique())
            supplements = []
            for year in years:
                try:
                    supplements.append(
                        client._fetch_isd_year(wban, int(year), Path("data/raw/noaa"))
                    )
                except requests.HTTPError as exc:
                    if exc.response.status_code != 404:
                        raise
                    logger.warning("Supplemental retired ISD year unavailable: %s/%s", wban, year)
            if not supplements:
                supplements = [pd.DataFrame(columns=["timestamp", "temp_f"])]
            supplement = pd.concat(supplements).drop_duplicates("timestamp").set_index("timestamp")
            observed = observed.fillna(sub[key].map(supplement["temp_f"]))
        missing_fraction = observed.isna().mean()
        if coverage_report is not None:
            coverage_report[ba] = {
                "station_id": ghcn,
                "expected_hours": len(sub),
                "observed_hours": int(observed.notna().sum()),
                "missing_pct": float(100 * missing_fraction),
                "lcd_missing_pct": float(100 * primary_missing.mean()),
                "isd_filled_hours": int((primary_missing & observed.notna()).sum()),
            }
        if missing_fraction > 0.02:
            raise ValueError(f"NOAA {ba} ({ghcn}) has {missing_fraction:.2%} missing weather (>2%)")
        last_observation = sub[key].where(observed.notna()).ffill()
        sub["temp_f"] = observed.ffill().where(
            sub[key] - last_observation <= pd.Timedelta(hours=max_gap_hours)
        )
        if coverage_report is not None:
            coverage_report[ba]["remaining_missing_pct"] = float(100 * sub["temp_f"].isna().mean())
        logger.info("NOAA %s (%s): %s/%s observed hours", ba, ghcn, observed.count(), len(sub))
        temp_frames.append(sub)
        if request_delay_sec > 0:
            time.sleep(request_delay_sec)

    weather = pd.concat(temp_frames, ignore_index=True)
    return out.drop(columns=["temp_f"], errors="ignore").merge(
        weather, on=join_keys, how="left", validate="many_to_one"
    )
