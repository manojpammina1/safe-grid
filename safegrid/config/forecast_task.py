"""Day-ahead forecast task definition — single source of truth for all models."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import yaml

DEFAULT_TASK_PATH = Path(__file__).resolve().parents[2] / "configs" / "forecast_task.yaml"
TIER_PATH = DEFAULT_TASK_PATH.parent / "tiers"


@dataclass(frozen=True)
class FeatureTier:
    name: str
    allowed_columns: tuple[str, ...]
    residual_base: str
    weather: str
    lag_mode: str

    def resolve(self, available: Iterable[str]) -> list[str]:
        missing = set(self.allowed_columns) - set(available)
        if missing:
            raise ValueError(f"{self.name} requires columns {sorted(missing)}")
        return list(self.allowed_columns)


def load_feature_tier(name: str) -> FeatureTier:
    if Path(name).name != name:
        raise ValueError("Use a named tier configuration")
    raw = yaml.safe_load((TIER_PATH / f"{name}.yaml").read_text(encoding="utf-8"))
    tier = FeatureTier(
        name=name, allowed_columns=tuple(raw["allowed_columns"]),
        residual_base=raw["residual_base"], weather=raw["weather"], lag_mode=raw["lag_mode"],
    )
    df_in = name.startswith("dfin_") or name == "legacy_rowshift"
    observed = {"temp_f", "hdh", "cdh"}
    forecast = {"temp_fcst_f", "hdh_fcst", "cdh_fcst"}
    columns = set(tier.allowed_columns)
    if ("demand_forecast" in columns) != df_in:
        raise ValueError(f"{name} has an inconsistent operator-forecast input")
    if columns & observed and tier.weather != "observed":
        raise ValueError(f"{name} exposes observed weather")
    if columns & forecast and tier.weather != "forecast":
        raise ValueError(f"{name} exposes forecast weather")
    expected_base = "demand_forecast" if df_in else "demand_lag_168"
    if tier.residual_base != expected_base or tier.residual_base not in columns:
        raise ValueError(f"{name} has an inconsistent residual base")
    return tier


@dataclass(frozen=True)
class ForecastTask:
    name: str = "day_ahead_24h"
    horizon_hours: int = 24
    allowed_lags: tuple[int, ...] = (24, 48, 168)
    banned_features: frozenset[str] = frozenset(
        {
            "demand_lag_1",
            "demand_roll_mean_24",
            "demand_roll_max_24",
            "temp_lag_1",
            "demand_forecast",
        }
    )
    exog_features: tuple[str, ...] = field(default_factory=tuple)
    base_forecast: str = "demand_lag_168"
    meta_columns: frozenset[str] = frozenset(
        {"demand", "demand_forecast", "timestamp", "ba_id", "net_generation", "total_interchange"}
    )

    @property
    def tabular_features(self) -> tuple[str, ...]:
        """Exogenous features and the seasonal reference forecast."""
        cols = list(self.exog_features)
        if self.base_forecast and self.base_forecast not in cols:
            cols.append(self.base_forecast)
        return tuple(cols)

    @property
    def nhits_exog_features(self) -> tuple[str, ...]:
        """Exogenous only (univariate y + exog in NeuralForecast)."""
        return self.exog_features


def load_forecast_task(path: Path | str | None = None) -> ForecastTask:
    task_path = Path(path) if path else DEFAULT_TASK_PATH
    raw = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    return ForecastTask(
        name=str(raw.get("name", "day_ahead_24h")),
        horizon_hours=int(raw.get("horizon_hours", 24)),
        allowed_lags=tuple(int(x) for x in raw.get("allowed_lags", [24, 48, 168])),
        banned_features=frozenset(raw.get("banned_features", [])),
        exog_features=tuple(raw.get("exog_features", [])),
        base_forecast=str(raw.get("base_forecast", "demand_lag_168")),
        meta_columns=frozenset(raw.get("meta_columns", [])),
    )


@lru_cache(maxsize=1)
def get_forecast_task() -> ForecastTask:
    return load_forecast_task()


def resolve_tabular_feature_cols(
    columns: Iterable[str],
    *,
    task: ForecastTask | None = None,
) -> list[str]:
    """Return ordered tabular feature columns present in *columns* (no banned cols)."""
    task = task or get_forecast_task()
    available = set(columns)
    out: list[str] = []
    for col in task.tabular_features:
        if col in available and col not in task.banned_features:
            out.append(col)
    assert_no_banned_features(out, task=task)
    return out


def resolve_exog_feature_cols(
    columns: Iterable[str],
    *,
    task: ForecastTask | None = None,
) -> list[str]:
    task = task or get_forecast_task()
    available = set(columns)
    out = [c for c in task.exog_features if c in available and c not in task.banned_features]
    assert_no_banned_features(out, task=task)
    return out


def assert_no_banned_features(cols: Iterable[str], *, task: ForecastTask | None = None) -> None:
    task = task or get_forecast_task()
    leaked = [c for c in cols if c in task.banned_features]
    if leaked:
        raise ValueError(f"Banned near-term features in model inputs: {leaked}")


def filter_dataframe_features(df, cols: list[str]):
    """Select feature columns for tabular models."""
    import pandas as pd

    assert_no_banned_features(cols)
    return df[cols].fillna(0.0) if isinstance(df, pd.DataFrame) else df
