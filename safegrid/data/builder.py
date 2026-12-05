"""Dataset builders: sample smoke data and EIA-930 orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from safegrid.config.logging_config import get_logger, log_step
from safegrid.features.lags import add_lag_features
from safegrid.features.rolling import add_rolling_features
from safegrid.features.temporal import add_temporal_features
from safegrid.features.weather import add_weather_features

logger = get_logger("data.builder")


def generate_synthetic_hourly(
    start: str = "2024-01-01",
    n_days: int = 31,
    ba_ids: list[str] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate synthetic hourly load for development (1-month default)."""
    rng = np.random.default_rng(seed)
    ba_ids = ba_ids or ["BA_A", "BA_B"]
    hours = pd.date_range(start, periods=n_days * 24, freq="h")
    rows = []
    for ba in ba_ids:
        base = 5000 if ba == "BA_A" else 3000
        for ts in hours:
            hour = ts.hour
            dow = ts.dayofweek
            seasonal = 500 * np.sin(2 * np.pi * ts.dayofyear / 365)
            diurnal = 800 * np.sin(2 * np.pi * (hour - 6) / 24)
            weekend = -200 if dow >= 5 else 0
            noise = rng.normal(0, 100)
            demand = base + seasonal + diurnal + weekend + noise
            temp_f = 55 + 15 * np.sin(2 * np.pi * ts.dayofyear / 365) + rng.normal(0, 3)
            rows.append(
                {
                    "timestamp": ts,
                    "ba_id": ba,
                    "demand": max(demand, 100),
                    "temp_f": temp_f,
                }
            )
    return pd.DataFrame(rows)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_temporal_features(df, ts_col="timestamp")
    out = add_weather_features(out, temp_col="temp_f", group_col="ba_id")
    out = add_lag_features(out, col="demand", group_col="ba_id")
    out = add_rolling_features(out, col="demand", group_col="ba_id")
    out["demand_same_hour_last_week"] = out.groupby("ba_id")["demand"].shift(168)
    return out.dropna().reset_index(drop=True)


def chronological_splits(
    df: pd.DataFrame,
    train_end: str = "2024-01-20",
    val_end: str = "2024-01-27",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ts = pd.to_datetime(df["timestamp"])
    train = df[ts <= pd.Timestamp(train_end)].copy()
    val = df[(ts > pd.Timestamp(train_end)) & (ts <= pd.Timestamp(val_end))].copy()
    test = df[ts > pd.Timestamp(val_end)].copy()
    return train, val, test


def build_sample_dataset(
    output_path: Path | str | None = None,
    n_days: int = 31,
    seed: int = 0,
) -> pd.DataFrame:
    if n_days < 8:
        raise ValueError("n_days must be >= 8 to support 168-hour lag features after dropna")
    raw = generate_synthetic_hourly(n_days=n_days, seed=seed)
    featured = engineer_features(raw)
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        featured.to_parquet(path, index=False)
    return featured


def load_or_build(output_path: Path | str, n_days: int = 31, seed: int = 0) -> pd.DataFrame:
    path = Path(output_path)
    if path.exists():
        return pd.read_parquet(path)
    return build_sample_dataset(path, n_days=n_days, seed=seed)


def build_from_config(cfg: DictConfig, root: Path | None = None) -> Path:
    """Dispatch dataset build based on config `dataset` field."""
    from safegrid.config.connections import validate_pipeline_keys

    root = root or Path(__file__).resolve().parents[2]
    dataset = cfg.get("dataset", "sample_1mo")
    if dataset == "eia930_v5":
        from safegrid.data.eia930_v5 import build_development

        return build_development(cfg, root)
    source = str(cfg.get("source", "bulk_csv")).lower()
    join_weather = bool(cfg.get("join_weather", dataset == "eia930_featured"))
    validate_pipeline_keys(source=source, join_weather=join_weather)
    logger.info("Dataset build started: dataset=%s", dataset)

    if dataset == "sample_1mo":
        with log_step(logger, "build_sample", n_days=cfg.n_days, seed=cfg.seed):
            out = root / cfg.output_path
            build_sample_dataset(out, n_days=int(cfg.n_days), seed=int(cfg.seed))
        logger.info("Wrote sample dataset to %s", out)
        return out

    if dataset == "eia930_v1":
        return build_eia930_v1(cfg, root)

    if dataset == "eia930_featured":
        return build_eia930_featured(cfg, root)

    raise ValueError(
        f"Unknown dataset: {dataset}. Supported: sample_1mo, eia930_v1, eia930_featured"
    )


def build_eia930_v1(cfg: DictConfig, root: Path) -> Path:
    """Build EIA-930 parquet + validation report.

    `source` selects the data path:
      - "bulk_csv" (default): PUDL/Zenodo six-month CSV archive (robust, no API).
      - "api": EIA Open Data JSON API (subject to rate limits / 5xx errors).
    """
    source = str(cfg.get("source", "bulk_csv")).lower()
    ba_ids = list(cfg.bas) if cfg.get("bas") else None

    if source in ("bulk_csv", "bulk", "zenodo", "csv"):
        from safegrid.data.eia930 import FALLBACK_TOP20_BAS_2023
        from safegrid.data.eia930_bulk import (
            BulkBuildConfig,
            build_eia930_dataset_bulk,
            rank_bas_from_bulk,
            resolve_ba_codes,
        )

        if ba_ids is None:
            try:
                ba_ids = rank_bas_from_bulk(
                    year=int(cfg.get("ranking_year", 2023)),
                    top_n=int(cfg.get("top_n_bas", 20)),
                    cache_dir=str(cfg.get("cache_dir", "data/raw/eia930")),
                    verify_checksum=bool(cfg.get("verify_checksum", True)),
                    download_timeout=int(cfg.get("download_timeout", 300)),
                )
            except Exception as exc:
                logger.warning("Bulk BA ranking failed (%s); using fallback list", exc)
                ba_ids = FALLBACK_TOP20_BAS_2023[: int(cfg.get("top_n_bas", 20))]
        else:
            ba_ids = resolve_ba_codes(ba_ids)
        bulk_cfg = BulkBuildConfig(
            start=str(cfg.start),
            end=str(cfg.end),
            frequency=str(cfg.get("frequency", "local-hourly")),
            validation_tolerance_pct=float(cfg.get("validation_tolerance_pct", 1.0)),
            cache_dir=str(cfg.get("cache_dir", "data/raw/eia930")),
            verify_checksum=bool(cfg.get("verify_checksum", True)),
            download_timeout=int(cfg.get("download_timeout", 300)),
        )
        with log_step(logger, "eia930_bulk", start=cfg.start, end=cfg.end):
            df, report = build_eia930_dataset_bulk(bulk_cfg, ba_ids=ba_ids)
        return _write_eia930_outputs(cfg, root, df, report)

    from safegrid.data.eia930 import EIA930BuildConfig, build_eia930_dataset

    build_cfg = EIA930BuildConfig(
        start=str(cfg.start),
        end=str(cfg.end),
        top_n_bas=int(cfg.get("top_n_bas", 20)),
        ranking_year=int(cfg.get("ranking_year", 2023)),
        frequency=str(cfg.get("frequency", "local-hourly")),
        validation_tolerance_pct=float(cfg.get("validation_tolerance_pct", 1.0)),
        chunk_days=int(cfg.get("chunk_days", 7)),
        min_chunk_days=int(cfg.get("min_chunk_days", 1)),
        max_retries=int(cfg.get("max_retries", 8)),
        request_timeout=int(cfg.get("request_timeout", 180)),
        request_delay_sec=float(cfg.get("request_delay_sec", 1.0)),
    )

    with log_step(logger, "eia930_pull", start=cfg.start, end=cfg.end):
        df, report = build_eia930_dataset(build_cfg, ba_ids=ba_ids)
    return _write_eia930_outputs(cfg, root, df, report)


def load_parquet(path: Path | str) -> pd.DataFrame:
    """Load a processed parquet dataset."""
    return pd.read_parquet(Path(path))


def eia930_locked_splits() -> dict[str, str]:
    """Locked Phase 1 train / val / test boundaries (bulk archive ends 2024-11-30)."""
    return {
        "train_end": "2023-06-30",
        "val_end": "2023-12-31",
        "test_start": "2024-01-01",
        "test_end": "2024-11-30",
    }


def engineer_eia930_features(
    df: pd.DataFrame,
    join_weather: bool = True,
    noaa_request_delay_sec: float = 1.0,
    noaa_chunk_months: bool = True,
    noaa_allow_proxy: bool = False,
    noaa_enable_proposed_stations: bool = False,
) -> pd.DataFrame:
    """Feature pipeline for EIA-930 hourly load (locked feature set)."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])

    if join_weather:
        from safegrid.data.noaa import join_weather_to_load

        with log_step(logger, "noaa_join"):
            out = join_weather_to_load(
                out,
                request_delay_sec=noaa_request_delay_sec,
                chunk_months=noaa_chunk_months,
                allow_proxy_fallback=noaa_allow_proxy,
                enable_proposed_stations=noaa_enable_proposed_stations,
            )

    out = engineer_features(out.drop(columns="timestamp_utc", errors="ignore"))
    return out


def build_eia930_featured(cfg: DictConfig, root: Path) -> Path:
    """Build featured EIA-930 parquet from raw v1 pull + weather join."""
    raw_path = root / cfg.get("input_path", "data/processed/eia930_v1.parquet")
    if not raw_path.exists():
        logger.info("Raw EIA-930 not found at %s; building v1 first", raw_path)
        v1_cfg = OmegaConf.create(
            {
                "dataset": "eia930_v1",
                "output_path": str(cfg.get("input_path", "data/processed/eia930_v1.parquet")),
                "report_path": str(
                    cfg.get("report_path", "data/processed/eia930_v1_validation.json")
                ),
                "source": str(cfg.get("source", "bulk_csv")),
                "cache_dir": str(cfg.get("cache_dir", "data/raw/eia930")),
                "verify_checksum": bool(cfg.get("verify_checksum", True)),
                "start": str(cfg.get("start", "2022-01-01")),
                "end": str(cfg.get("end", "2024-11-30")),
                "top_n_bas": int(cfg.get("top_n_bas", 20)),
                "ranking_year": int(cfg.get("ranking_year", 2023)),
                "bas": cfg.get("bas"),
                "frequency": str(cfg.get("frequency", "local-hourly")),
                "validation_tolerance_pct": float(cfg.get("validation_tolerance_pct", 1.0)),
            }
        )
        build_eia930_v1(v1_cfg, root)

    with log_step(logger, "load_eia930_raw", path=str(raw_path)):
        raw = load_parquet(raw_path)
    logger.info("Loaded %s raw rows (%s BAs)", len(raw), raw["ba_id"].nunique())

    with log_step(logger, "engineer_features"):
        featured = engineer_eia930_features(
            raw,
            join_weather=bool(cfg.get("join_weather", True)),
            noaa_request_delay_sec=float(cfg.get("noaa_request_delay_sec", 1.0)),
            noaa_chunk_months=bool(cfg.get("noaa_chunk_months", True)),
            noaa_allow_proxy=bool(cfg.get("noaa_allow_proxy", False)),
            noaa_enable_proposed_stations=bool(cfg.get("noaa_enable_proposed_stations", False)),
        )

    out_path = root / cfg.output_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_parquet(out_path, index=False)

    splits = eia930_locked_splits()
    meta = {
        "rows": len(featured),
        "n_bas": int(featured["ba_id"].nunique()),
        "columns": list(featured.columns),
        "splits": splits,
    }
    meta_path = root / cfg.get("meta_path", "data/processed/eia930_featured_meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info(
        "EIA-930 featured saved: %s rows, %s BAs -> %s",
        len(featured),
        featured["ba_id"].nunique(),
        out_path,
    )
    return out_path


def _write_eia930_outputs(cfg: DictConfig, root: Path, df: pd.DataFrame, report) -> Path:
    out_path = root / cfg.output_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    report_path = root / cfg.get("report_path", "data/processed/eia930_v1_validation.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    summary = report.to_dict()["summary"]
    logger.info(
        "EIA-930 v1 saved: %s rows, %s BAs -> %s",
        len(df),
        df["ba_id"].nunique(),
        out_path,
    )
    logger.info("Validation report -> %s", report_path)
    logger.info(
        "Validation summary: %s monthly failures, %s gap flags",
        summary["n_monthly_failures"],
        summary["n_gap_flags"],
    )
    return out_path
