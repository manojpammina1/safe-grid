"""Forecast-safe feature columns for Phase 3 FL (day-ahead task)."""

from __future__ import annotations

from safegrid.config.forecast_task import get_forecast_task, resolve_exog_feature_cols

# Legacy alias — day-ahead task excludes target, ids, and near-term lags via forecast_task.yaml.
EXCLUDED_MLP_COLUMNS = frozenset(get_forecast_task().meta_columns)

NOWCAST_COLUMNS = frozenset({"net_generation", "total_interchange"})


def default_forecast_safe_features(columns: list[str] | tuple[str, ...]) -> list[str]:
    """Primary FL feature list: day-ahead exog only (no banned near-term lags)."""
    return resolve_exog_feature_cols(columns)


def resolve_feature_cols(
    columns: list[str] | tuple[str, ...],
    *,
    feature_cols: list[str] | None = None,
    include_nowcast: bool = False,
) -> list[str]:
    if feature_cols is not None:
        from safegrid.config.forecast_task import assert_no_banned_features

        assert_no_banned_features(feature_cols)
        return list(feature_cols)
    cols = default_forecast_safe_features(columns)
    if include_nowcast:
        cols = cols + [c for c in NOWCAST_COLUMNS if c in columns and c not in cols]
    return cols
