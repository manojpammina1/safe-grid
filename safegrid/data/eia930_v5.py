"""Paper B development data with timestamp-only coverage for sealed years."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from omegaconf import DictConfig
from pandas.tseries.holiday import USFederalHolidayCalendar

from safegrid.data.eia930_bulk import ZENODO_FILE_URL, _md5, read_balance_csv
from safegrid.data.noaa import BA_REPORTING_TIMEZONE, join_weather_to_load
from safegrid.features.temporal import add_temporal_features

DEV_LAST_DAY = pd.Timestamp("2024-12-31")
HOUR = pd.Timedelta(hours=1)


def fetch_release(cfg: DictConfig, root: Path) -> dict[str, Path]:
    """Cache the pinned archive bytes and verify each release checksum."""
    cache = root / str(cfg.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(item: tuple[str, str]) -> tuple[str, Path]:
        half, expected = item
        dest = cache / f"eia930-{half}.zip"
        if dest.exists():
            if _md5(dest) != expected:
                raise ValueError(f"Checksum mismatch in pinned cache: {dest}")
            return half, dest
        url = ZENODO_FILE_URL.format(rec=int(cfg.archive_record), name=dest.name)
        part = dest.with_suffix(".zip.part")
        for attempt in range(3):
            try:
                digest = hashlib.md5()
                with requests.get(url, timeout=90, stream=True) as response:
                    response.raise_for_status()
                    with part.open("wb") as handle:
                        for chunk in response.iter_content(chunk_size=1 << 20):
                            digest.update(chunk)
                            handle.write(chunk)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch from {url}")
                part.replace(dest)
                return half, dest
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError(f"Unable to fetch {url}")

    with ThreadPoolExecutor(max_workers=3) as pool:
        return dict(pool.map(fetch, sorted(cfg.archive_md5.items())))


def utc_calendar(start: str, end: str, timezone: str) -> pd.DatetimeIndex:
    first = pd.Timestamp(start).tz_localize(timezone).tz_convert("UTC")
    stop = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(timezone).tz_convert("UTC")
    return pd.date_range(first, stop, freq="h", inclusive="left", name="timestamp")


def calendar_features(
    observed: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    timezone: str,
    *,
    publication_lag_hours: int,
) -> pd.DataFrame:
    """Keep gaps in place and look up each lag at its exact UTC instant."""
    observed = observed.drop_duplicates("timestamp_utc").set_index("timestamp_utc")
    frame = observed[["demand", "demand_forecast"]].reindex(calendar)
    frame["calendar_gap"] = ~calendar.isin(observed.index)
    local = calendar.tz_convert(timezone)
    origin = local.normalize().tz_convert("UTC")
    frame["local_timestamp"] = local.tz_localize(None)
    frame["forecast_origin_utc"] = origin
    for lag in (24, 48, 168):
        source = calendar - lag * HOUR
        available = source + (1 + publication_lag_hours) * HOUR <= origin
        values = frame["demand"].reindex(source).to_numpy()
        frame[f"demand_lag_{lag}"] = pd.Series(values, index=calendar).where(available)
    return frame


def _coverage(
    metadata: pd.DataFrame, cfg: DictConfig
) -> tuple[dict[str, dict], dict[str, str]]:
    coverage = {}
    excluded = {}
    for ba in cfg.bas:
        rows = metadata.loc[metadata["ba_id"] == ba, "timestamp_utc"]
        per_split = {}
        for split, (start, end) in cfg.splits.items():
            calendar = utc_calendar(start, end, BA_REPORTING_TIMEZONE[ba])
            present = int(calendar.isin(rows).sum())
            missing = len(calendar) - present
            per_split[split] = {
                "expected_hours": len(calendar),
                "observed_timestamps": present,
                "missing_hours": missing,
                "missing_hour_pct": 100.0 * missing / len(calendar),
            }
        coverage[ba] = per_split
        failures = [
            f"{split} {row['missing_hour_pct']:.3f}%"
            for split, row in per_split.items()
            if row["missing_hour_pct"] > float(cfg.max_missing_hour_pct)
        ]
        if failures:
            excluded[ba] = "Missing-hour threshold exceeded in " + ", ".join(failures)
    return coverage, excluded


def _assert_development_archive(metadata: pd.DataFrame) -> None:
    for ba, rows in metadata.groupby("ba_id"):
        local = rows["timestamp_utc"].dt.tz_convert(BA_REPORTING_TIMEZONE[ba])
        if (local.dt.tz_localize(None).dt.normalize() > DEV_LAST_DAY).any():
            raise PermissionError(f"Archive contains sealed-hour records for {ba}")


def build_development(cfg: DictConfig, root: Path) -> Path:
    """Build 2022–24 features. H1/H2 are projected to BA and timestamps only."""
    if pd.Timestamp(cfg.splits.val[1]) > DEV_LAST_DAY:
        raise PermissionError("Development data ends on 2024-12-31 in each reporting clock")
    if cfg.tier not in {"T0", "T-oracle"}:
        raise ValueError(f"Unsupported feature tier {cfg.tier}")
    output = root / str(cfg.output_path)
    report_path = root / str(cfg.coverage_path)
    if output.exists() or report_path.exists():
        raise FileExistsError("Choose unused development and coverage output paths")

    archives = fetch_release(cfg, root)
    timestamp_frames = []
    development_frames = []
    for half, path in archives.items():
        metadata = read_balance_csv(path, list(cfg.bas), timestamps_only=True)
        timestamp_frames.append(metadata)
        if int(half[:4]) <= DEV_LAST_DAY.year:
            _assert_development_archive(metadata)
            development_frames.append(read_balance_csv(path, list(cfg.bas)))

    coverage, excluded = _coverage(pd.concat(timestamp_frames, ignore_index=True), cfg)
    raw = pd.concat(development_frames, ignore_index=True)
    raw["demand"] = raw["demand"].where(raw["demand"].gt(0))
    frames = []
    for ba in cfg.bas:
        if ba in excluded:
            continue
        timezone = BA_REPORTING_TIMEZONE[ba]
        frame = calendar_features(
            raw.loc[raw["ba_id"] == ba],
            utc_calendar(cfg.start, cfg.splits.val[1], timezone),
            timezone,
            publication_lag_hours=int(cfg.demand_publication_lag_hours),
        )
        frame["ba_id"] = ba
        frames.append(frame.reset_index())
    if not frames:
        raise ValueError(f"No eligible BAs: {excluded}")
    development = pd.concat(frames, ignore_index=True)
    if cfg.tier == "T-oracle":
        development = join_weather_to_load(
            development.assign(timestamp_utc=development["timestamp"]),
            allow_proxy_fallback=bool(cfg.get("noaa_allow_proxy", False)),
            enable_proposed_stations=bool(cfg.get("noaa_enable_proposed_stations", False)),
        ).drop(columns="timestamp_utc")
    development = add_temporal_features(development, ts_col="local_timestamp")
    holidays = USFederalHolidayCalendar().holidays(start=cfg.start, end=cfg.splits.val[1])
    local_day = development["local_timestamp"].dt.normalize()
    development["is_holiday"] = local_day.isin(holidays).astype(int)
    development["split"] = ""
    for split in ("train", "val"):
        first, last = cfg.splits[split]
        development.loc[local_day.between(first, last), "split"] = split
    development = development.loc[development["split"].ne("")]
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    development.to_parquet(output, index=False)
    report = {
        "archive_record": int(cfg.archive_record),
        "archive_version": str(cfg.archive_version),
        "archive_md5": dict(cfg.archive_md5),
        "tier": str(cfg.tier),
        "sealed_coverage_basis": "unique reported UTC timestamps; target values were not read",
        "per_ba": coverage,
        "excluded": excluded,
        "development_rows": int(len(development)),
        "development_bas": sorted(development["ba_id"].unique()),
        "development_rows_by_split": development["split"].value_counts().to_dict(),
        "unusable_development_targets_by_split": (
            development["demand"].isna().groupby(development["split"]).sum().to_dict()
        ),
    }
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return output
