"""Forecast-safe feature columns for Phase 3 FL (primary experiment)."""

from __future__ import annotations

# Excluded from MLP inputs: target, ids, time, EIA nowcast fields, and the additive base.
EXCLUDED_MLP_COLUMNS = frozenset(
    {
        "demand",
        "timestamp",
        "ba_id",
        "demand_forecast",
        "net_generation",
        "total_interchange",
    }
)

NOWCAST_COLUMNS = frozenset({"net_generation", "total_interchange"})


def default_forecast_safe_features(columns: list[str] | tuple[str, ...]) -> list[str]:
    """Primary FL feature list: temporal, weather, lagged demand (no NG/TI, no base forecast)."""
    return [c for c in columns if c not in EXCLUDED_MLP_COLUMNS]


def resolve_feature_cols(
    columns: list[str] | tuple[str, ...],
    *,
    feature_cols: list[str] | None = None,
    include_nowcast: bool = False,
) -> list[str]:
    if feature_cols is not None:
        return list(feature_cols)
    cols = default_forecast_safe_features(columns)
    if include_nowcast:
        cols = cols + [c for c in NOWCAST_COLUMNS if c in columns and c not in cols]
    return cols
