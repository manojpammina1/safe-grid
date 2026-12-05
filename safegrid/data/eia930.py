"""EIA-930 hourly balancing-authority data via EIA Open Data API v2."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import pandas as pd
import requests

from safegrid.config.env import get_env, load_dotenv
from safegrid.config.logging_config import get_logger, log_progress, log_step

logger = get_logger("data.eia930")

API_ROOT = "https://api.eia.gov/v2"
REGION_DATA_ROUTE = "electricity/rto/region-data/data"

# Circuit breaker: abort the API path after this many consecutive request
# failures (EIA API outage) rather than splitting/retrying indefinitely.
MAX_CONSECUTIVE_FAILURES = 8

# EIA Grid Monitor region-data type codes (Form EIA-930)
METRIC_TYPES = {
    "demand": "D",
    "demand_forecast": "DF",
    "net_generation": "NG",
    "total_interchange": "TI",
}

# EIA Grid Monitor respondent codes (not all ISO abbreviations match CSV labels).
# Aliases map common shorthand -> CSV "Balancing Authority" code.
BA_ALIASES: dict[str, str] = {
    "SO": "SOCO",
    "APS": "AZPS",
    "SPP": "SWPP",
}

# Fallback top-20 BAs by 2023 annual demand (Grid Monitor codes; ranked offline).
FALLBACK_TOP20_BAS_2023 = [
    "PJM",
    "ERCO",
    "MISO",
    "CISO",
    "NYIS",
    "ISNE",
    "SWPP",
    "TVA",
    "DUK",
    "SOCO",
    "AECI",
    "PACE",
    "PACW",
    "FPL",
    "FPC",
    "AZPS",
    "LDWP",
    "BANC",
    "PSEI",
    "SC",
]

# Latest date in PUDL/Zenodo record 14252683 (v11.0.0) bulk CSVs.
BULK_ARCHIVE_END = "2024-11-30"


@dataclass
class EIA930BuildConfig:
    start: str = "2022-01-01"
    end: str = "2024-12-31"
    top_n_bas: int = 20
    ranking_year: int = 2023
    frequency: str = "local-hourly"
    validation_tolerance_pct: float = 1.0
    chunk_days: int = 7
    min_chunk_days: int = 1
    max_retries: int = 8
    request_timeout: int = 180
    request_delay_sec: float = 1.0


@dataclass
class ValidationReport:
    per_ba: list[dict[str, Any]] = field(default_factory=list)
    monthly_checks: list[dict[str, Any]] = field(default_factory=list)
    gap_flags: list[dict[str, Any]] = field(default_factory=list)
    top_bas: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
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


class EIA930Client:
    """Thin client for EIA API v2 region-data (EIA-930 hourly grid monitor)."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout: int = 180,
        max_retries: int = 8,
        request_delay_sec: float = 1.0,
        session: requests.Session | None = None,
    ):
        load_dotenv()
        self.api_key = api_key or get_env("EIA_API_KEY", required=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self.request_delay_sec = request_delay_sec
        self.session = session or requests.Session()
        self.session.headers.setdefault("Accept", "application/json")

    def _url(self, route: str) -> str:
        return f"{API_ROOT}/{route.strip('/')}/"

    def _get_json(
        self, route: str, params: dict[str, Any], max_retries: int | None = None
    ) -> dict[str, Any]:
        params = {**params, "api_key": self.api_key}
        url = self._url(route)
        attempts = max_retries if max_retries is not None else self.max_retries
        last_err: Exception | None = None
        for attempt in range(attempts):
            try:
                logger.debug(
                    "EIA GET %s respondent=%s type=%s start=%s end=%s offset=%s",
                    route,
                    params.get("facets[respondent][]"),
                    params.get("facets[type][]"),
                    params.get("start"),
                    params.get("end"),
                    params.get("offset", 0),
                )
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code in (429, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()
                if not resp.text.strip():
                    raise ValueError("Empty response body")
                payload = resp.json()
                if payload.get("error"):
                    raise RuntimeError(str(payload["error"]))
                if self.request_delay_sec > 0:
                    time.sleep(self.request_delay_sec)
                return payload
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                last_err = exc
                wait = min(2 ** (attempt + 1), 60)
                logger.warning(
                    "EIA request failed (attempt %s/%s, wait=%ss): %s",
                    attempt + 1,
                    attempts,
                    wait,
                    exc,
                )
                time.sleep(wait)
        raise RuntimeError(f"EIA API failed after {attempts} retries") from last_err

    def fetch_data_page(
        self,
        respondent: str,
        metric_type: str,
        start: str,
        end: str,
        frequency: str = "local-hourly",
        offset: int = 0,
        length: int = 5000,
        max_retries: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        params = {
            "frequency": frequency,
            "data[0]": "value",
            "facets[respondent][]": respondent,
            "facets[type][]": metric_type,
            "start": _to_api_datetime(start),
            "end": _to_api_datetime(end, end_of_day=True),
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": length,
        }
        payload = self._get_json(REGION_DATA_ROUTE, params, max_retries=max_retries)
        response = payload.get("response", {})
        rows = response.get("data", [])
        total = int(response.get("total", len(rows)))
        return rows, total

    def fetch_series(
        self,
        respondent: str,
        metric_type: str,
        start: str,
        end: str,
        frequency: str = "local-hourly",
        max_retries: int | None = None,
    ) -> pd.DataFrame:
        """Fetch all pages for one BA / metric / date range."""
        frames: list[pd.DataFrame] = []
        offset = 0
        length = 5000
        while True:
            rows, total = self.fetch_data_page(
                respondent,
                metric_type,
                start,
                end,
                frequency,
                offset,
                length,
                max_retries=max_retries,
            )
            if not rows:
                break
            frames.append(_rows_to_frame(rows, respondent, metric_type))
            offset += len(rows)
            if offset >= total:
                break
        if not frames:
            return pd.DataFrame(columns=["timestamp", "ba_id", "value", "metric"])
        out = pd.concat(frames, ignore_index=True)
        return out.drop_duplicates(subset=["timestamp", "ba_id", "metric"]).sort_values("timestamp")

    def list_respondents(self) -> list[str]:
        """List available BA respondent codes from facet metadata."""
        payload = self._get_json("electricity/rto/region-data/facet/respondent", {})
        facet = payload.get("response", {}).get("facet", {})
        rows = facet.get("data", [])
        return sorted({r.get("id") for r in rows if r.get("id")})

    def rank_bas_by_demand(
        self,
        year: int = 2023,
        top_n: int = 20,
        frequency: str = "local-hourly",
        respondents: list[str] | None = None,
    ) -> list[str]:
        """Rank BAs by total demand in `year`; return top_n codes."""
        respondents = respondents or self.list_respondents()
        totals: dict[str, float] = {}
        start = f"{year}-01-01"
        end = f"{year}-12-31"
        for ba in respondents:
            try:
                df = self.fetch_series(ba, METRIC_TYPES["demand"], start, end, frequency)
                if df.empty:
                    continue
                totals[ba] = float(df["value"].sum())
            except Exception as exc:
                logger.warning("Skipping BA %s in ranking: %s", ba, exc)
        if not totals:
            logger.warning("Ranking failed; using fallback top-%s BA list", top_n)
            return FALLBACK_TOP20_BAS_2023[:top_n]
        ranked = sorted(totals.items(), key=lambda x: x[1], reverse=True)
        return [ba for ba, _ in ranked[:top_n]]


def _to_api_datetime(date_str: str, end_of_day: bool = False) -> str:
    ts = pd.Timestamp(date_str)
    if end_of_day and ts.hour == 0 and "T" not in date_str:
        return ts.strftime("%Y-%m-%dT23")
    if "T" in date_str:
        return date_str
    return ts.strftime("%Y-%m-%dT00")


def _rows_to_frame(rows: list[dict[str, Any]], respondent: str, metric_type: str) -> pd.DataFrame:
    records = []
    for row in rows:
        period = row.get("period")
        value = row.get("value")
        if period is None or value is None:
            continue
        records.append(
            {
                "timestamp": pd.to_datetime(period),
                "ba_id": row.get("respondent", respondent),
                "value": float(value),
                "metric": metric_type,
            }
        )
    return pd.DataFrame.from_records(records)


def _day_chunks(start: str, end: str, chunk_days: int = 7) -> Iterator[tuple[str, str]]:
    """Split [start, end] into windows of at most chunk_days."""
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    cursor = start_ts
    delta = pd.Timedelta(days=max(1, chunk_days) - 1)
    while cursor <= end_ts:
        chunk_end = min(cursor + delta, end_ts)
        yield cursor.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        cursor = chunk_end + pd.Timedelta(days=1)


def fetch_series_resilient(
    client: EIA930Client,
    respondent: str,
    metric_type: str,
    start: str,
    end: str,
    frequency: str = "local-hourly",
    min_chunk_days: int = 1,
) -> pd.DataFrame:
    """Fetch series; on failure split date range and retry (handles EIA 504 timeouts)."""
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    span_days = (end_ts - start_ts).days + 1

    try:
        return client.fetch_series(
            respondent, metric_type, start, end, frequency, max_retries=2
        )
    except RuntimeError as exc:
        if span_days <= min_chunk_days:
            raise
        mid_ts = start_ts + pd.Timedelta(days=span_days // 2 - 1)
        if mid_ts < start_ts:
            mid_ts = start_ts
        left_end = mid_ts.strftime("%Y-%m-%d")
        right_start = (mid_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        logger.info(
            "Splitting %s %s (%s..%s) after error: %s",
            respondent,
            metric_type,
            start,
            end,
            exc,
        )
        left = fetch_series_resilient(
            client, respondent, metric_type, start, left_end, frequency, min_chunk_days
        )
        right = fetch_series_resilient(
            client, respondent, metric_type, right_start, end, frequency, min_chunk_days
        )
        if left.empty:
            return right
        if right.empty:
            return left
        return (
            pd.concat([left, right], ignore_index=True)
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
        )


def fetch_ba_all_metrics(
    client: EIA930Client,
    ba_id: str,
    start: str,
    end: str,
    frequency: str = "local-hourly",
    chunk_days: int = 7,
    min_chunk_days: int = 1,
) -> pd.DataFrame:
    """Fetch demand, forecast, net generation, interchange for one BA."""
    merged: pd.DataFrame | None = None
    metric_items = list(METRIC_TYPES.items())
    consecutive_failures = 0
    for mi, (col_name, type_code) in enumerate(metric_items, start=1):
        log_progress(
            logger,
            mi,
            len(metric_items),
            f"{ba_id}: fetching {col_name} ({type_code})",
        )
        parts: list[pd.DataFrame] = []
        chunks = list(_day_chunks(start, end, chunk_days))
        for ci, (chunk_start, chunk_end) in enumerate(chunks, start=1):
            try:
                chunk = fetch_series_resilient(
                    client,
                    ba_id,
                    type_code,
                    chunk_start,
                    chunk_end,
                    frequency,
                    min_chunk_days,
                )
                consecutive_failures = 0
                if not chunk.empty:
                    parts.append(chunk)
                    logger.debug(
                        "%s %s: %s rows (%s to %s)",
                        ba_id,
                        col_name,
                        len(chunk),
                        chunk_start,
                        chunk_end,
                    )
            except Exception as exc:
                consecutive_failures += 1
                logger.warning(
                    "Missing %s for %s (%s to %s): %s",
                    col_name,
                    ba_id,
                    chunk_start,
                    chunk_end,
                    exc,
                )
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(
                        f"EIA API failed on {consecutive_failures} consecutive requests "
                        f"(last: {ba_id}/{col_name} {chunk_start}..{chunk_end}). The EIA "
                        "Open Data API appears to be unavailable. Use the robust bulk "
                        "source instead: set `source: bulk_csv` in your data config."
                    ) from exc
            if len(chunks) > 3:
                log_progress(
                    logger,
                    ci,
                    len(chunks),
                    f"{ba_id}/{col_name} chunk {chunk_start}",
                    every=max(1, len(chunks) // 4),
                )
        if not parts:
            continue
        series = pd.concat(parts, ignore_index=True)
        series = series.drop_duplicates(subset=["timestamp"]).rename(columns={"value": col_name})
        series = series[["timestamp", "ba_id", col_name]]
        merged = series if merged is None else merged.merge(
            series, on=["timestamp", "ba_id"], how="outer"
        )
    if merged is None:
        return pd.DataFrame(columns=["timestamp", "ba_id", *METRIC_TYPES.keys()])
    return merged.sort_values(["ba_id", "timestamp"]).reset_index(drop=True)


def build_eia930_dataset(
    cfg: EIA930BuildConfig,
    client: EIA930Client | None = None,
    ba_ids: list[str] | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Download, merge, and validate EIA-930 hourly data for top BAs."""
    client = client or EIA930Client(
        timeout=cfg.request_timeout,
        max_retries=cfg.max_retries,
        request_delay_sec=cfg.request_delay_sec,
    )
    report = ValidationReport()

    logger.info(
        "Building EIA-930 dataset: %s to %s, top_n=%s, frequency=%s, chunk_days=%s",
        cfg.start,
        cfg.end,
        cfg.top_n_bas,
        cfg.frequency,
        cfg.chunk_days,
    )

    if ba_ids is None:
        with log_step(logger, "rank_bas", year=cfg.ranking_year, top_n=cfg.top_n_bas):
            try:
                ba_ids = client.rank_bas_by_demand(cfg.ranking_year, cfg.top_n_bas, cfg.frequency)
            except Exception as exc:
                logger.warning("BA ranking failed (%s); using fallback list", exc)
                ba_ids = FALLBACK_TOP20_BAS_2023[: cfg.top_n_bas]
    report.top_bas = list(ba_ids)
    logger.info("Target BAs (%s): %s", len(ba_ids), ", ".join(ba_ids))

    frames: list[pd.DataFrame] = []
    for i, ba in enumerate(ba_ids, start=1):
        log_progress(logger, i, len(ba_ids), f"Fetching BA {ba}")
        with log_step(logger, "fetch_ba", ba=ba):
            df_ba = fetch_ba_all_metrics(
                client,
                ba,
                cfg.start,
                cfg.end,
                cfg.frequency,
                chunk_days=cfg.chunk_days,
                min_chunk_days=cfg.min_chunk_days,
            )
        if df_ba.empty:
            report.gap_flags.append({"ba_id": ba, "issue": "no_data_returned"})
            continue
        stats = _ba_stats(df_ba, cfg.start, cfg.end)
        report.per_ba.append(stats)
        logger.info(
            "BA %s: %s rows, missing=%.2f%%, demand_mean=%s MWh",
            ba,
            stats["rows"],
            stats["missing_pct"],
            stats["demand_mean_mwh"],
        )
        if stats["missing_pct"] > 1.0:
            report.gap_flags.append(
                {
                    "ba_id": ba,
                    "issue": "missing_hours_gt_1pct",
                    "missing_pct": stats["missing_pct"],
                }
            )
        frames.append(df_ba)

    if not frames:
        raise RuntimeError("No EIA-930 data fetched for any BA. Check API key and connectivity.")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["ba_id", "timestamp"]).reset_index(drop=True)

    try:
        with log_step(logger, "monthly_validation", tolerance_pct=cfg.validation_tolerance_pct):
            report.monthly_checks = validate_monthly_demand(
                client, df, tolerance_pct=cfg.validation_tolerance_pct, frequency=cfg.frequency
            )
        n_fail = sum(1 for m in report.monthly_checks if not m.get("within_tolerance", True))
        logger.info(
            "Monthly validation: %s checks, %s failures",
            len(report.monthly_checks),
            n_fail,
        )
    except Exception as exc:
        logger.warning("Monthly validation skipped: %s", exc)

    logger.info(
        "EIA-930 build complete: %s rows, %s BAs, %s gap flags",
        len(df),
        df["ba_id"].nunique(),
        len(report.gap_flags),
    )
    return df, report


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


def validate_monthly_demand(
    client: EIA930Client,
    df: pd.DataFrame,
    tolerance_pct: float = 1.0,
    frequency: str = "local-hourly",
) -> list[dict[str, Any]]:
    """Compare hourly-aggregated monthly demand vs EIA monthly API totals."""
    if "demand" not in df.columns or df["demand"].isna().all():
        return []

    checks: list[dict[str, Any]] = []
    hourly = df.dropna(subset=["demand"]).copy()
    hourly["month"] = pd.to_datetime(hourly["timestamp"]).dt.to_period("M").astype(str)

    for ba_id, grp in hourly.groupby("ba_id"):
        monthly_hourly = grp.groupby("month", as_index=False)["demand"].sum()
        for _, row in monthly_hourly.iterrows():
            month = row["month"]
            hourly_sum = float(row["demand"])
            month_start = f"{month}-01"
            month_end = (pd.Period(month, freq="M").end_time).strftime("%Y-%m-%d")
            try:
                api_df = client.fetch_series(
                    ba_id,
                    METRIC_TYPES["demand"],
                    month_start,
                    month_end,
                    frequency="monthly",
                )
                if api_df.empty:
                    continue
                eia_total = float(api_df["value"].sum())
            except Exception:
                continue
            if eia_total == 0:
                continue
            diff_pct = abs(hourly_sum - eia_total) / eia_total * 100.0
            checks.append(
                {
                    "ba_id": ba_id,
                    "month": month,
                    "hourly_sum_mwh": round(hourly_sum, 2),
                    "eia_monthly_mwh": round(eia_total, 2),
                    "diff_pct": round(diff_pct, 4),
                    "within_tolerance": diff_pct <= tolerance_pct,
                }
            )
    return checks
