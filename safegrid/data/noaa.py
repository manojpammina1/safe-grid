"""NOAA hourly weather ETL for EIA-930 BA joins (Phase 1).

Primary source: **NCEI LCD v2** yearly CSV files (hourly dry-bulb), downloaded per
GHCN station id (``USW000{WBAN}``). No API rate limit; cache-friendly.

``NOAA_API_TOKEN`` validates against the **CDO v2** API (header ``token``) per
https://www.ncdc.noaa.gov/cdo-web/webservices/v2 — required for pipeline sign-off.

Falls back to NCEI ``global-hourly`` JSON API if LCD download fails.
"""

from __future__ import annotations

import gzip
import io
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import requests

from safegrid.config.env import get_env, load_dotenv
from safegrid.config.logging_config import get_logger, log_progress

logger = get_logger("data.noaa")

NCEI_DATA_URL = "https://www.ncei.noaa.gov/access/services/data/v1"
CDO_API_ROOT = "https://www.ncei.noaa.gov/cdo-web/api/v2"
LCD_V2_URL = (
    "https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/{year}/LCD_{ghcn}_{year}.csv"
)
LCD_TEMP_COL = "HourlyDryBulbTemperature"
ISD_ARCHIVE_URL = "https://www.ncei.noaa.gov/pub/data/noaa/{year}/{usaf}-{wban}-{year}.gz"

# 5-digit WBAN codes for anchor airports per BA (EIA Grid Monitor respondent).
BA_STATION_WBAN: dict[str, str] = {
    "PJM": "13739",  # Philadelphia Intl
    "ERCO": "12960",  # Houston Bush
    "MISO": "94846",  # Chicago O'Hare
    "CISO": "23234",  # San Francisco Intl
    "NYIS": "94728",  # NYC Central Park
    "ISNE": "14739",  # Boston Logan
    "SWPP": "13985",  # Kansas City Intl
    "TVA": "13897",  # Nashville
    "DUK": "13881",  # Charlotte Douglas, author-approved 2026-11-10
    "SOCO": "13874",  # Atlanta Hartsfield
    "AECI": "13985",  # Kansas City (same region as SWPP)
    "PACE": "24127",  # Salt Lake City, author-approved 2026-11-10
    "PACW": "24233",  # Portland
    "FPL": "12839",  # Miami
    "FPC": "12842",  # Tampa
    "AZPS": "23183",  # Phoenix Sky Harbor
    "LDWP": "23174",  # Los Angeles Intl
    "BANC": "23230",  # Sacramento
    "PSEI": "24233",  # Seattle (PDX proxy)
    "SC": "13721",  # Columbia SC
}

# Approved by the author on 2026-11-10. Publication configs enable this set.
PROPOSED_BA_STATION_WBAN = {
    "BPAT": "24229",
    "CPLE": "13722",
    "LGEE": "93821",
    "NEVP": "23169",
    "PSCO": "03017",
    "SRP": "23183",
}

# EIA reporting clocks, checked against local and UTC timestamps in the 2024
# EIA-930 BALANCE archive. MISO reports fixed Eastern Standard Time.
BA_REPORTING_TIMEZONE = {
    "PJM": "America/New_York",
    "ERCO": "America/Chicago",
    "MISO": "Etc/GMT+5",
    "CISO": "America/Los_Angeles",
    "NYIS": "America/New_York",
    "ISNE": "America/New_York",
    "SWPP": "America/Chicago",
    "TVA": "America/Chicago",
    "DUK": "America/New_York",
    "SOCO": "America/Chicago",
    "AECI": "America/Chicago",
    "PACE": "America/Denver",
    "PACW": "America/Los_Angeles",
    "FPL": "America/New_York",
    "FPC": "America/New_York",
    "AZPS": "America/Phoenix",
    "LDWP": "America/Los_Angeles",
    "BANC": "America/Los_Angeles",
    "PSEI": "America/Los_Angeles",
    "SC": "America/New_York",
    "BPAT": "America/Los_Angeles",
    "CPLE": "America/New_York",
    "LGEE": "Etc/GMT+5",
    "NEVP": "America/Los_Angeles",
    "PSCO": "America/Denver",
    "SRP": "America/Phoenix",
}

# LCDv2's PDF form uses standard time. The station-year CSV DATE field can
# follow DST, as verified against the UTC METAR remarks around both 2024
# transitions. The Phoenix CSV even follows Pacific offsets.
LCD_TIMEZONE_BY_WBAN = {
    wban: BA_REPORTING_TIMEZONE[ba] for ba, wban in BA_STATION_WBAN.items()
}
LCD_TIMEZONE_BY_WBAN.update({
    "94846": "America/Chicago",      # Chicago for MISO
    "13874": "America/New_York",     # Atlanta for SOCO
    "24157": "America/Los_Angeles",  # Spokane for PACE
    "23183": "America/Los_Angeles",  # Phoenix CSV clock for AZPS
    "93821": "America/New_York",     # Louisville station civil clock
    "24229": "America/Los_Angeles",
    "13722": "America/New_York",
    "23169": "America/Los_Angeles",
    "03017": "America/Denver",
})

# ISD station id = 6-digit USAF + 5-digit WBAN (Integrated Surface Database).
WBAN_TO_USAF: dict[str, str] = {
    "13739": "723150",
    "12960": "722430",
    "94846": "725300",
    "23234": "724940",
    "94728": "725033",
    "14739": "725090",
    "13985": "724460",
    "13897": "723270",
    "13724": "723140",
    "13881": "723140",
    "13874": "722190",
    "24157": "725724",
    "24127": "725720",
    "24229": "726980",
    "13722": "723060",
    "93821": "724230",
    "23169": "723860",
    "03017": "725650",
    "24233": "726980",
    "12839": "722020",
    "12842": "722110",
    "23183": "722780",
    "23174": "722950",
    "23230": "724830",
    "13721": "723100",
}

# Per-BA ISD ids (preferred over 999999+WBAN placeholder).
BA_STATION_ISD: dict[str, str] = {
    ba: f"{WBAN_TO_USAF[wban]}{wban}"
    for ba, wban in BA_STATION_WBAN.items()
    if wban in WBAN_TO_USAF
}


def wban_to_isd_station(wban: str) -> str:
    """Convert 5-digit WBAN to ISD 11-digit global-hourly station id."""
    wban = str(wban).strip().zfill(5)
    if len(wban) == 11 and wban.isdigit():
        return wban
    usaf = WBAN_TO_USAF.get(wban, "999999")
    return f"{usaf}{wban}"


def isd_station_for_ba(ba: str) -> str:
    """Resolve EIA BA code to ISD station id for global-hourly API."""
    if ba in BA_STATION_ISD:
        return BA_STATION_ISD[ba]
    wban = BA_STATION_WBAN.get(ba)
    if wban:
        return wban_to_isd_station(wban)
    raise KeyError(f"No weather station mapping for BA {ba}")


def ghcn_for_ba(ba: str) -> str:
    """GHCN id for LCD v2 files (US airport/surface stations: USW000 + WBAN)."""
    wban = BA_STATION_WBAN.get(ba)
    if not wban:
        raise KeyError(f"No weather station mapping for BA {ba}")
    return f"USW000{wban.zfill(5)}"


def _lcd_temp_to_fahrenheit(series: pd.Series) -> pd.Series:
    """LCD may ship °F (whole) or °C depending on file; infer from value range."""
    vals = pd.to_numeric(series, errors="coerce")
    med = float(vals.dropna().median()) if vals.notna().any() else 50.0
    if med > 45:
        return vals
    return vals * 9.0 / 5.0 + 32.0


def _lcd_timestamp_utc(raw: pd.DataFrame) -> pd.Series:
    """Use the UTC METAR timestamp embedded in LCD remarks, including at DST."""
    civil_date = pd.to_datetime(raw["DATE"], errors="coerce").dt.normalize().dt.tz_localize("UTC")
    remarks = raw.get("REM", pd.Series("", index=raw.index)).astype("string")
    metar = remarks.str.extract(
        r"\b(?:METAR|SPECI)\s+(?:COR\s+)?[A-Z0-9]{4}\s+(\d{6})Z\b", expand=False
    )
    day = metar.str[:2]
    clock = pd.to_timedelta(metar.str[2:4] + ":" + metar.str[4:6] + ":00", errors="coerce")
    date = civil_date.where(civil_date.dt.strftime("%d").eq(day))
    # An observation's UTC day can differ from its civil day at midnight.
    for offset in (-1, 1):
        adjacent = civil_date + pd.Timedelta(days=offset)
        date = date.fillna(adjacent.where(adjacent.dt.strftime("%d").eq(day)))
    return date + clock


def parse_isd_hourly_temperature(content: bytes) -> pd.DataFrame:
    """Parse UTC and QC-passed temperature from the documented ISD fixed fields."""
    records = []
    for row in gzip.decompress(content).decode("ascii").splitlines():
        if len(row) < 93 or row[92] not in "01459" or row[87:92] == "+9999":
            continue
        records.append((row[15:27], int(row[87:92]) / 10))
    frame = pd.DataFrame(records, columns=["timestamp", "temp_c"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="%Y%m%d%H%M", utc=True)
    frame["temp_f"] = frame["temp_c"] * 9 / 5 + 32
    frame["timestamp"] = frame["timestamp"].dt.floor("h")
    return frame[["timestamp", "temp_f"]].drop_duplicates("timestamp")


# Back-compat alias
BA_WEATHER_STATIONS: dict[str, str] = dict(BA_STATION_ISD)
wban_to_ncei_station = wban_to_isd_station


def parse_tmp_to_fahrenheit(raw: object) -> float:
    """Parse ISD TMP field (e.g. '+0078,1' tenths °C) to °F."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return np.nan
    text = str(raw).strip()
    if not text or text.startswith("+9999") or text.startswith("9999"):
        return np.nan
    token = text.split(",")[0].strip()
    sign = -1.0 if token.startswith("-") else 1.0
    token = token.lstrip("+-")
    try:
        val = float(token)
    except ValueError:
        return np.nan
    if val >= 9990:
        return np.nan
    # ISD CSV/JSON: '+0078,1' = 7.8 °C (tenths); bare numbers > 80 are usually tenths too.
    if "," in text or text.startswith(("+", "-")):
        celsius = sign * val / 10.0
    else:
        celsius = sign * (val / 10.0 if val > 80 else val)
    return celsius * 9.0 / 5.0 + 32.0


def _month_ranges(start: str, end: str) -> Iterator[tuple[str, str]]:
    """Yield (month_start, month_end) date strings for chunked API pulls."""
    cur = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    while cur <= end_ts:
        period = cur.to_period("M")
        month_end = (period + 1).to_timestamp() - pd.Timedelta(days=1)
        if month_end > end_ts:
            month_end = end_ts
        yield cur.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d")
        cur = (period + 1).to_timestamp()


class NOAAClient:
    """Fetch hourly temperature via LCD v2 CSV (primary) or global-hourly API."""

    def __init__(
        self,
        token: str | None = None,
        timeout: int = 120,
        max_retries: int = 3,
        request_delay_sec: float = 0.25,
        chunk_months: bool = True,
        prefer_lcd: bool = True,
    ):
        load_dotenv()
        self.token = token or get_env("NOAA_API_TOKEN", required=False)
        if not self.token:
            raise EnvironmentError(
                "NOAA_API_TOKEN missing. Get one at https://www.ncdc.noaa.gov/cdo-web/token"
            )
        self.timeout = timeout
        self.max_retries = max_retries
        self.request_delay_sec = request_delay_sec
        self.chunk_months = chunk_months
        self.prefer_lcd = prefer_lcd
        self.session = requests.Session()
        self.session.headers["token"] = self.token

    def _fetch_isd_year(self, wban: str, year: int, cache_dir: Path) -> pd.DataFrame:
        usaf = WBAN_TO_USAF.get(wban)
        if not usaf:
            raise ValueError(f"UNKNOWN verified ISD identifier for WBAN {wban}")
        filename = f"{usaf}-{wban}-{year}.gz"
        path = cache_dir / filename
        if path.exists():
            content = path.read_bytes()
        else:
            url = ISD_ARCHIVE_URL.format(year=year, usaf=usaf, wban=wban)
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            content = response.content
        result = parse_isd_hourly_temperature(content)
        if not path.exists():
            path.write_bytes(content)
        return result

    def _fetch_lcd_year(
        self, ghcn_id: str, year: int, cache_dir: Path, as_utc: bool = False
    ) -> pd.DataFrame:
        source = "lcd_metar_utc" if as_utc else "lcd"
        cache_file = cache_dir / f"{source}_{ghcn_id}_{year}.parquet"
        if cache_file.exists():
            return pd.read_parquet(cache_file)

        url = LCD_V2_URL.format(year=year, ghcn=ghcn_id)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                if self.request_delay_sec > 0:
                    time.sleep(self.request_delay_sec)
                resp = self.session.get(url, timeout=self.timeout)
                resp.raise_for_status()
                raw = pd.read_csv(
                    io.BytesIO(resp.content),
                    usecols=lambda c: c in ("DATE", LCD_TEMP_COL, "REM"),
                    low_memory=False,
                )
                if "DATE" not in raw.columns or LCD_TEMP_COL not in raw.columns:
                    return pd.DataFrame(columns=["timestamp", "temp_f"])
                raw["timestamp"] = (
                    _lcd_timestamp_utc(raw)
                    if as_utc
                    else pd.to_datetime(raw["DATE"], errors="coerce")
                )
                raw["temp_f"] = _lcd_temp_to_fahrenheit(raw[LCD_TEMP_COL])
                out = raw.dropna(subset=["timestamp", "temp_f"]).copy()
                out["timestamp"] = out["timestamp"].dt.floor("h")
                out = out[["timestamp", "temp_f"]].drop_duplicates(subset=["timestamp"])
                out.to_parquet(cache_file, index=False)
                logger.info("LCD %s %s: %s hourly rows", ghcn_id, year, len(out))
                return out
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                wait = min(2 ** (attempt + 1), 30)
                logger.warning("LCD download failed %s (%s): %s", url, attempt + 1, exc)
                time.sleep(wait)
        raise RuntimeError(f"LCD fetch failed for {ghcn_id} {year}") from last_err

    def _fetch_chunk(
        self, station_id: str, start: str, end: str
    ) -> pd.DataFrame:
        start_iso = f"{start}T00:00:00Z"
        end_iso = f"{end}T23:59:59Z"
        params: dict[str, Any] = {
            "dataset": "global-hourly",
            "stations": station_id,
            "startDate": start_iso,
            "endDate": end_iso,
            "dataTypes": "TMP",
            "units": "standard",
            "format": "json",
            "includeAttributes": "false",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                if self.request_delay_sec > 0:
                    time.sleep(self.request_delay_sec)
                resp = self.session.get(NCEI_DATA_URL, params=params, timeout=self.timeout)
                resp.raise_for_status()
                rows = resp.json()
                if not rows:
                    return pd.DataFrame(columns=["timestamp", "temp_f"])
                frame = pd.DataFrame(rows)
                if "DATE" not in frame.columns or "TMP" not in frame.columns:
                    return pd.DataFrame(columns=["timestamp", "temp_f"])
                frame["timestamp"] = pd.to_datetime(frame["DATE"], utc=True)
                frame["temp_f"] = frame["TMP"].map(parse_tmp_to_fahrenheit)
                out = frame[["timestamp", "temp_f"]].dropna(subset=["temp_f"])
                out["timestamp"] = out["timestamp"].dt.floor("h")
                return out.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                wait = min(2 ** (attempt + 1), 30)
                logger.warning(
                    "NOAA chunk failed %s..%s (attempt %s): %s",
                    start,
                    end,
                    attempt + 1,
                    exc,
                )
                time.sleep(wait)
        raise RuntimeError(f"NOAA fetch failed for {start}..{end}") from last_err

    def fetch_hourly_temp_f(
        self,
        station_id: str,
        start: str,
        end: str,
        cache_dir: Path | str = "data/raw/noaa",
        *,
        ghcn_id: str | None = None,
        reporting_timezone: str | None = None,
        lcd_timezone: str | None = None,
        as_utc: bool = False,
    ) -> pd.DataFrame:
        """Return hourly temperature in UTC or on the BA's naive reporting clock."""
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        key = ghcn_id or station_id
        source = "lcd" if self.prefer_lcd else "isd"
        clock = f"{lcd_timezone or 'native'}_{reporting_timezone or 'native'}".replace("/", "-")
        # Legacy combined caches contain indistinguishable local and UTC timestamps.
        basis = "utc" if as_utc else "local"
        period = f"{start}_{end}".replace(":", "")
        cache_file = cache / f"wx_{basis}_{key}_{source}_{clock}_{period}.parquet"
        if cache_file.exists():
            return pd.read_parquet(cache_file)

        output_timezone = "UTC" if as_utc else None
        start_ts = pd.Timestamp(start, tz=output_timezone)
        end_ts = pd.Timestamp(end, tz=output_timezone)
        if len(end) == 10:
            end_ts += pd.Timedelta(hours=23)
        bounds = pd.DatetimeIndex([start_ts, end_ts])
        if not as_utc:
            bounds = bounds.tz_localize(reporting_timezone)
        parts: list[pd.DataFrame] = []

        if self.prefer_lcd and (ghcn_id or str(station_id).startswith("USW")):
            ghcn = ghcn_id or station_id
            convert_lcd = (
                not as_utc and reporting_timezone and lcd_timezone
                and lcd_timezone != reporting_timezone
            )
            lcd_bounds = bounds.tz_convert(lcd_timezone) if (as_utc or convert_lcd) else bounds
            for year in range(lcd_bounds[0].year, lcd_bounds[1].year + 1):
                try:
                    part = self._fetch_lcd_year(ghcn, year, cache, as_utc)
                except RuntimeError as exc:
                    logger.warning("%s", exc)
                    continue
                if not part.empty:
                    parts.append(part)
            if parts:
                lcd = pd.concat(parts, ignore_index=True)
                if convert_lcd:
                    # The cache has collapsed repeated fall hours, so their
                    # UTC instant is unknown when clocks differ.
                    station_time = lcd["timestamp"].dt.tz_localize(
                        lcd_timezone, ambiguous="NaT", nonexistent="NaT"
                    )
                    lcd["timestamp"] = (
                        station_time.dt.tz_convert(reporting_timezone).dt.tz_localize(None)
                    )
                lcd = lcd[lcd["timestamp"].between(start_ts, end_ts)]
                parts = [lcd] if not lcd.empty else []

        if not parts:
            logger.info("LCD unavailable for %s; trying global-hourly API", station_id)
            if station_id.startswith("USW000"):
                isd = wban_to_isd_station(station_id[-5:])
            else:
                isd = station_id if station_id.isdigit() else isd_station_for_ba(station_id)
            utc_bounds = bounds.tz_convert("UTC") if bounds.tz is not None else bounds
            utc_start, utc_end = utc_bounds.strftime("%Y-%m-%d")
            ranges = (
                _month_ranges(utc_start, utc_end) if self.chunk_months else [(utc_start, utc_end)]
            )
            for m_start, m_end in ranges:
                part = self._fetch_chunk(isd, m_start, m_end)
                if part.empty:
                    continue
                if not as_utc:
                    part["timestamp"] = part["timestamp"].dt.tz_convert(reporting_timezone)
                    if reporting_timezone:
                        part["timestamp"] = part["timestamp"].dt.tz_localize(None)
                parts.append(part)

        if not parts:
            return pd.DataFrame(columns=["timestamp", "temp_f"])
        result = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["timestamp"])
        result = result[(result["timestamp"] >= start_ts) & (result["timestamp"] <= end_ts)]
        result = result.sort_values("timestamp")
        if not result.empty:
            result.to_parquet(cache_file, index=False)
        return result


def join_weather_to_load(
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

    client = NOAAClient(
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
            supplements = [client._fetch_isd_year(wban, int(year), Path("data/raw/noaa"))
                           for year in years]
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
