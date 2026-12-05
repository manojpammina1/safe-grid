"""EIA-930 hourly data via bulk six-month CSVs (PUDL/Zenodo archive).

The EIA Open Data JSON API is frequently rate-limited and returns 503/504/500
errors for hourly region-data pulls. This module is a robust alternative that
downloads the PUDL "Raw EIA Form 930" six-month CSV archives from Zenodo
(public domain, md5-checksummed) and extracts the same fields the API path
produces. It is the preferred source for reproducible bulk builds.

Source: https://zenodo.org/records/14252683 (archived from
https://www.eia.gov/electricity/gridmonitor/). License: U.S. Government Works
(public domain).
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from safegrid.config.logging_config import get_logger, log_progress, log_step

logger = get_logger("data.eia930_bulk")

ZENODO_RECORD_ID = 14252683
ZENODO_FILE_URL = "https://zenodo.org/api/records/{rec}/files/{name}/content"

# md5 checksums per half-year (from the Zenodo datapackage, record 14252683).
HALF_YEAR_MD5: dict[str, str] = {
    "2015half2": "f4bdbb7157e4273f1545748114a910eb",
    "2016half1": "9ec5da453428caef7c6f39db16811028",
    "2016half2": "307b3c29a184b0edb134faed491f160f",
    "2017half1": "28e91211d45070d170a52e566a077448",
    "2017half2": "eb28e5b5b36d67d2d5a6ee0dae130b95",
    "2018half1": "935b85be7e987ad0eb8c8ad8c24e6bf2",
    "2018half2": "1d0fe5d2bd12f650a80fbadbb8dbbfff",
    "2019half1": "e48f2ddeafa32d1d841be20471f98022",
    "2019half2": "abc6acacd65b16c957103e0e9fae8308",
    "2020half1": "354a1cda5b568fb34fea6d4ffd38fb28",
    "2020half2": "4012ed27c60582232348c3f19250441f",
    "2021half1": "8f56adfa0206e68932a8317c41d8dcdb",
    "2021half2": "7d949e9a6f017b09dd0a272c07e621f6",
    "2022half1": "915340b2854763dd2fe9e1bb93a630a5",
    "2022half2": "b3963a209ea8b5377e514feefb7aab67",
    "2023half1": "f58ba96b7c728c96f2df71541c7ab4ed",
    "2023half2": "cd38200368a5f1fcaf292c2b224f6619",
    "2024half1": "60ae3315f963080242655998d978f37a",
    "2024half2": "d926ac3a3d489099674d88829c13945f",
}

# EIA-930 BALANCE CSV header -> our canonical schema. We use the raw
# (non-adjusted, non-imputed) reported columns.
COLUMN_MAP: dict[str, str] = {
    "Demand (MW)": "demand",
    "Demand Forecast (MW)": "demand_forecast",
    "Net Generation (MW)": "net_generation",
    "Total Interchange (MW)": "total_interchange",
}

BA_COL = "Balancing Authority"
DATA_DATE_COL = "Data Date"
LOCAL_TIME_COL = "Local Time at End of Hour"
UTC_TIME_COL = "UTC Time at End of Hour"
DEMAND_COL = "Demand (MW)"

# PUDL/Zenodo v11 bulk archive ends 2024-11-30 (no Dec 2024 in static files).
BULK_ARCHIVE_END = "2024-11-30"

READ_COLS = [BA_COL, LOCAL_TIME_COL, UTC_TIME_COL, *COLUMN_MAP.keys()]
CHUNK_ROWS = 400_000


@dataclass
class BulkBuildConfig:
    start: str = "2022-01-01"
    end: str = "2024-12-31"
    frequency: str = "local-hourly"
    validation_tolerance_pct: float = 1.0
    cache_dir: str = "data/raw/eia930"
    verify_checksum: bool = True
    download_timeout: int = 300


@dataclass
class ValidationReport:
    per_ba: list[dict[str, Any]] = field(default_factory=list)
    monthly_checks: list[dict[str, Any]] = field(default_factory=list)
    gap_flags: list[dict[str, Any]] = field(default_factory=list)
    top_bas: list[str] = field(default_factory=list)
    source: str = "bulk_csv_zenodo_14252683"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "top_bas": self.top_bas,
            "per_ba": self.per_ba,
            "monthly_checks": self.monthly_checks,
            "gap_flags": self.gap_flags,
            "summary": {
                "n_bas": len(self.top_bas),
                "n_monthly_failures": sum(
                    1 for m in self.monthly_checks if not m.get("within_tolerance", True)
                ),
                "n_gap_flags": len(self.gap_flags),
            },
        }


def half_years_in_range(start: str, end: str) -> list[str]:
    """Return the half-year keys (e.g. '2024half1') overlapping [start, end]."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    keys: list[str] = []
    for year in range(start_ts.year, end_ts.year + 1):
        for half, h_start, h_end in (
            (1, pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-06-30 23:59:59")),
            (2, pd.Timestamp(f"{year}-07-01"), pd.Timestamp(f"{year}-12-31 23:59:59")),
        ):
            if h_start <= end_ts and h_end >= start_ts:
                keys.append(f"{year}half{half}")
    return keys


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_half_year(
    half_year: str,
    cache_dir: Path | str,
    verify_checksum: bool = True,
    timeout: int = 300,
    session: requests.Session | None = None,
) -> Path:
    """Download (and cache) one half-year EIA-930 ZIP from Zenodo, md5-verified."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    name = f"eia930-{half_year}.zip"
    dest = cache / name
    expected = HALF_YEAR_MD5.get(half_year)

    if dest.exists():
        if not verify_checksum or expected is None or _md5(dest) == expected:
            logger.info("Using cached %s", dest)
            return dest
        logger.warning("Cached %s failed checksum; re-downloading", dest)

    url = ZENODO_FILE_URL.format(rec=ZENODO_RECORD_ID, name=name)
    logger.info("Downloading %s -> %s", url, dest)
    sess = session or requests
    resp = sess.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    tmp = dest.with_suffix(".zip.part")
    with tmp.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            if chunk:
                f.write(chunk)
    if verify_checksum and expected is not None:
        got = _md5(tmp)
        if got != expected:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for {name}: expected {expected}, got {got}"
            )
    tmp.replace(dest)
    logger.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def resolve_ba_codes(ba_ids: list[str]) -> list[str]:
    """Map aliases (SO, APS, SPP) to EIA Grid Monitor CSV respondent codes."""
    from safegrid.data.eia930 import BA_ALIASES

    resolved: list[str] = []
    for ba in ba_ids:
        key = ba.upper()
        resolved.append(BA_ALIASES.get(key, ba))
    return resolved


def _normalize_balance_chunk(
    chunk: pd.DataFrame, *, timestamps_only: bool = False
) -> pd.DataFrame:
    hour = pd.Timedelta(hours=1)
    local = pd.to_datetime(
        chunk[LOCAL_TIME_COL], format="%m/%d/%Y %I:%M:%S %p", errors="coerce"
    )
    utc = pd.to_datetime(
        chunk[UTC_TIME_COL], format="%m/%d/%Y %I:%M:%S %p", errors="coerce", utc=True
    )
    out = chunk.assign(timestamp=local - hour, timestamp_utc=utc - hour, ba_id=chunk[BA_COL])
    keep = ["timestamp", "timestamp_utc", "ba_id"]
    out = out.dropna(subset=["timestamp", "timestamp_utc"])
    if timestamps_only:
        return out[keep]
    out = out.rename(columns=COLUMN_MAP)
    for col in COLUMN_MAP.values():
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out[[*keep, *COLUMN_MAP.values()]]


def read_balance_csv(
    zip_path: Path | str, ba_ids: list[str] | None = None, *, timestamps_only: bool = False
) -> pd.DataFrame:
    """Read the BALANCE page from a half-year ZIP into the canonical schema.

    Output columns: timestamp, timestamp_utc, ba_id, demand, demand_forecast,
    net_generation, total_interchange. `timestamp` is local start-of-hour
    (EIA reports local end-of-hour; we subtract one hour).
    """
    zip_path = Path(zip_path)
    wanted: set[str] | None = None
    if ba_ids is not None:
        wanted = {b.upper() for b in resolve_ba_codes(ba_ids)}

    columns = [BA_COL, LOCAL_TIME_COL, UTC_TIME_COL] if timestamps_only else READ_COLS
    parts: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path) as z:
        members = [n for n in z.namelist() if "balance" in n.lower() and n.lower().endswith(".csv")]
        if not members:
            raise RuntimeError(f"No balance CSV found in {zip_path} (members={z.namelist()})")
        member = members[0]
        with z.open(member) as fh:
            reader = pd.read_csv(
                io.TextIOWrapper(fh, encoding="utf-8"),
                usecols=lambda c: c in columns,
                dtype={BA_COL: str},
                thousands=",",
                chunksize=CHUNK_ROWS,
            )
            for chunk in reader:
                if wanted is not None:
                    chunk = chunk[chunk[BA_COL].str.upper().isin(wanted)]
                if chunk.empty:
                    continue
                parts.append(_normalize_balance_chunk(chunk, timestamps_only=timestamps_only))

    if not parts:
        metrics = [] if timestamps_only else list(COLUMN_MAP.values())
        return pd.DataFrame(columns=["timestamp", "timestamp_utc", "ba_id", *metrics])
    return pd.concat(parts, ignore_index=True)


def rank_bas_from_bulk(
    year: int = 2023,
    top_n: int = 20,
    cache_dir: str | Path = "data/raw/eia930",
    verify_checksum: bool = True,
    download_timeout: int = 300,
) -> list[str]:
    """Rank BAs by total demand in `year` using cached bulk CSVs (no API)."""
    totals: dict[str, float] = {}
    for half in (1, 2):
        hy = f"{year}half{half}"
        zip_path = download_half_year(
            hy,
            cache_dir,
            verify_checksum=verify_checksum,
            timeout=download_timeout,
        )
        with zipfile.ZipFile(zip_path) as z:
            member = [n for n in z.namelist() if "balance" in n.lower()][0]
            with z.open(member) as fh:
                for chunk in pd.read_csv(
                    io.TextIOWrapper(fh, encoding="utf-8"),
                    usecols=[BA_COL, DEMAND_COL],
                    dtype={BA_COL: str},
                    thousands=",",
                    chunksize=CHUNK_ROWS,
                ):
                    chunk[DEMAND_COL] = pd.to_numeric(chunk[DEMAND_COL], errors="coerce")
                    agg = chunk.groupby(BA_COL, as_index=False)[DEMAND_COL].sum()
                    for _, row in agg.iterrows():
                        ba = str(row[BA_COL])
                        totals[ba] = totals.get(ba, 0.0) + float(row[DEMAND_COL])

    if not totals:
        from safegrid.data.eia930 import FALLBACK_TOP20_BAS_2023

        logger.warning("Bulk ranking empty; using fallback top-%s list", top_n)
        return FALLBACK_TOP20_BAS_2023[:top_n]

    ranked = sorted(totals.items(), key=lambda x: x[1], reverse=True)
    top = [ba for ba, _ in ranked[:top_n]]
    logger.info("Ranked top-%s BAs for %s: %s", top_n, year, ", ".join(top))
    return top


def cap_end_to_archive(end: str) -> str:
    """Clip end date to bulk archive coverage if needed."""
    end_ts = pd.Timestamp(end)
    cap = pd.Timestamp(BULK_ARCHIVE_END)
    if end_ts > cap:
        logger.warning(
            "Requested end %s exceeds bulk archive (%s); clipping to archive end",
            end,
            BULK_ARCHIVE_END,
        )
        return BULK_ARCHIVE_END
    return end


def _ba_stats(df: pd.DataFrame, start: str, end: str) -> dict[str, Any]:
    ts = pd.to_datetime(df["timestamp"])
    expected_hours = int((pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 3600) + 24
    n_rows = len(df)
    missing_pct = max(0.0, (1.0 - n_rows / expected_hours) * 100.0) if expected_hours else 0.0
    demand = df["demand"].dropna() if "demand" in df.columns else pd.Series(dtype=float)
    return {
        "ba_id": df["ba_id"].iloc[0],
        "rows": n_rows,
        "start": str(ts.min()),
        "end": str(ts.max()),
        "expected_hours": expected_hours,
        "missing_pct": round(missing_pct, 3),
        "demand_mean_mwh": round(float(demand.mean()), 2) if len(demand) else None,
        "demand_max_mwh": round(float(demand.max()), 2) if len(demand) else None,
    }


def build_eia930_dataset_bulk(
    cfg: BulkBuildConfig,
    ba_ids: list[str],
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Build EIA-930 hourly dataset from the Zenodo bulk CSV archive.

    Returns a (dataframe, report) tuple matching the API path's schema.
    """
    report = ValidationReport()
    ba_ids = resolve_ba_codes(ba_ids)
    report.top_bas = list(ba_ids)
    effective_end = cap_end_to_archive(cfg.end)

    keys = half_years_in_range(cfg.start, effective_end)
    logger.info(
        "Building EIA-930 (bulk CSV): %s to %s, %s BAs, %s half-year file(s): %s",
        cfg.start,
        effective_end,
        len(ba_ids),
        len(keys),
        ", ".join(keys),
    )
    logger.info("Target BAs (%s): %s", len(ba_ids), ", ".join(ba_ids))

    frames: list[pd.DataFrame] = []
    for i, hy in enumerate(keys, start=1):
        log_progress(logger, i, len(keys), f"Processing half-year {hy}")
        with log_step(logger, "bulk_half_year", half_year=hy):
            zip_path = download_half_year(
                hy,
                cfg.cache_dir,
                verify_checksum=cfg.verify_checksum,
                timeout=cfg.download_timeout,
                session=session,
            )
            part = read_balance_csv(zip_path, ba_ids)
        logger.info("  %s: %s rows for target BAs", hy, len(part))
        if not part.empty:
            frames.append(part)

    if not frames:
        raise RuntimeError(
            "No EIA-930 bulk data extracted. Check the date range and BA codes."
        )

    df = pd.concat(frames, ignore_index=True)
    start_ts = pd.Timestamp(cfg.start)
    end_ts = pd.Timestamp(effective_end) + pd.Timedelta(hours=23)
    ts = pd.to_datetime(df["timestamp"])
    df = df[(ts >= start_ts) & (ts <= end_ts)]
    df = (
        df.drop_duplicates(subset=["ba_id", "timestamp_utc"])
        .sort_values(["ba_id", "timestamp_utc"])
        .reset_index(drop=True)
    )

    for ba, grp in df.groupby("ba_id"):
        stats = _ba_stats(grp, cfg.start, effective_end)
        report.per_ba.append(stats)
        logger.info(
            "BA %s: %s rows, missing=%.2f%%, demand_mean=%s MWh",
            ba,
            stats["rows"],
            stats["missing_pct"],
            stats["demand_mean_mwh"],
        )
        if stats["missing_pct"] > cfg.validation_tolerance_pct:
            report.gap_flags.append(
                {
                    "ba_id": ba,
                    "issue": "missing_hours_gt_tolerance",
                    "missing_pct": stats["missing_pct"],
                }
            )

    requested = {b.upper() for b in ba_ids}
    present = {str(b).upper() for b in df["ba_id"].unique()}
    for missing in sorted(requested - present):
        report.gap_flags.append({"ba_id": missing, "issue": "no_data_returned"})

    report.monthly_checks = _monthly_self_consistency(df, cfg.validation_tolerance_pct)

    logger.info(
        "EIA-930 bulk build complete: %s rows, %s BAs, %s gap flags",
        len(df),
        df["ba_id"].nunique(),
        len(report.gap_flags),
    )
    return df, report


def _monthly_self_consistency(df: pd.DataFrame, tolerance_pct: float) -> list[dict[str, Any]]:
    """Per-BA monthly demand totals + observed-vs-expected hour coverage.

    Bulk CSVs are the EIA source of record, so cross-checking against the EIA
    monthly API would be circular. Instead we report monthly demand sums and
    flag months whose hour coverage deviates from the calendar expectation.
    """
    if "demand" not in df.columns or df["demand"].isna().all():
        return []
    checks: list[dict[str, Any]] = []
    work = df.dropna(subset=["demand"]).copy()
    work["month"] = pd.to_datetime(work["timestamp"]).dt.to_period("M")
    for (ba_id, month), grp in work.groupby(["ba_id", "month"]):
        expected_hours = month.end_time.day * 24
        observed = len(grp)
        coverage_pct = observed / expected_hours * 100.0
        checks.append(
            {
                "ba_id": ba_id,
                "month": str(month),
                "hourly_sum_mwh": round(float(grp["demand"].sum()), 2),
                "observed_hours": observed,
                "expected_hours": expected_hours,
                "coverage_pct": round(coverage_pct, 3),
                "within_tolerance": abs(100.0 - coverage_pct) <= tolerance_pct,
            }
        )
    return checks
