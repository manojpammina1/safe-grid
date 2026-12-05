"""Publication-aware target histories and donor training for cold-start validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from safegrid.config.forecast_task import FeatureTier
from safegrid.data.eia930_v5 import utc_calendar
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.federated.loop import run_fl_inprocess
from safegrid.federated.partitions import ClientArrays, _to_arrays
from safegrid.federated.scaling import ResidualScaler
from safegrid.models.fed_residual_mlp import FedResidualMLP, TrainConfig
from safegrid.training.seeds import set_seed


@dataclass
class ColdStartSplit:
    target: str
    history_days: int
    onboarding_utc: pd.Timestamp
    donors: pd.DataFrame
    train: pd.DataFrame
    evaluation: pd.DataFrame
    history_mean: float
    expected_history_hours: int
    available_history_hours: int
    missing_history_hours: int


def cold_start_split(
    frame: pd.DataFrame,
    target: str,
    days: int,
    onboarding: str,
    tier: FeatureTier,
    *,
    window_days: int = 56,
    publication_lag_hours: int = 1,
    history_observations: pd.DataFrame | None = None,
) -> ColdStartSplit:
    if days not in {30, 90, 365}:
        raise ValueError("Use the pre-registered 30, 90, or 365-day history")
    if tier.residual_base != "demand_lag_168":
        raise ValueError("Cold start requires the DF-out residual reference")
    zone = BA_REPORTING_TIMEZONE[target]
    local = pd.Timestamp(onboarding)
    origin = local.tz_localize(zone).tz_convert("UTC")
    first = (local - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    last = (local - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    calendar = utc_calendar(first, last, zone)
    cutoff = origin - pd.Timedelta(hours=1 + publication_lag_hours)
    legal_calendar = calendar[calendar <= cutoff]
    observed = (
        frame.loc[(frame["ba_id"] == target) & frame["timestamp"].isin(legal_calendar)]
        .sort_values("timestamp")
        .copy()
    )
    if observed.empty:
        raise ValueError(f"No legal target history for {target}/{onboarding}/{days}")
    raw_history = frame if history_observations is None else history_observations
    history = (
        raw_history.loc[
            (raw_history["ba_id"] == target) & raw_history["timestamp"].isin(legal_calendar)
        ]
        .dropna(subset=["demand"])
        .set_index("timestamp")["demand"]
    )
    if history.index.duplicated().any():
        raise ValueError("Target history timestamps must be unique")
    for lag in (24, 48, 168):
        earlier = observed["timestamp"] - pd.Timedelta(hours=lag)
        values = history.reindex(pd.DatetimeIndex(earlier)).to_numpy()
        prior_origin = observed["forecast_origin_utc"]
        permitted = earlier + pd.Timedelta(hours=1 + publication_lag_hours) <= prior_origin
        observed[f"demand_lag_{lag}"] = np.where(permitted, values, np.nan)
    for lag in (24, 48):
        observed[f"demand_lag_{lag}"] = observed[f"demand_lag_{lag}"].fillna(
            observed["demand_lag_168"]
        )
    train = observed.dropna(subset=["demand", *tier.allowed_columns])
    stop = (local + pd.Timedelta(days=window_days)).tz_localize(zone).tz_convert("UTC")
    evaluation = (
        frame.loc[
            (frame["ba_id"] == target) & frame["timestamp"].ge(origin) & frame["timestamp"].lt(stop)
        ]
        .sort_values("timestamp")
        .copy()
    )
    donors = frame.loc[(frame["ba_id"] != target) & frame["timestamp"].le(cutoff)].copy()
    if train.empty or evaluation.empty or donors.empty:
        raise ValueError(f"Incomplete cold-start split for {target}/{onboarding}/{days}")
    return ColdStartSplit(
        target,
        days,
        origin,
        donors,
        train,
        evaluation,
        float(history.mean()),
        len(calendar),
        len(history),
        len(legal_calendar) - len(history),
    )


def history_client(
    train: pd.DataFrame, tier: FeatureTier, *, evaluation: pd.DataFrame | None = None
) -> ClientArrays:
    features = tier.resolve(train.columns)
    ba = str(train["ba_id"].iloc[0])
    if train["ba_id"].nunique() != 1:
        raise ValueError("A client must contain exactly one BA")
    x, y, base = _to_arrays(train, features, base_col=tier.residual_base, max_rows=None, seed=0)
    empty = train.iloc[:0]
    xv, yv, bv = _to_arrays(
        empty if evaluation is None else evaluation,
        features,
        base_col=tier.residual_base,
        max_rows=None,
        seed=0,
    )
    scaler = ResidualScaler.fit(x, y, base)
    return ClientArrays(
        ba, x, y, base, xv, yv, bv, x[:0], y[:0], base[:0], features, len(x), scaler
    )


def fine_tune(
    parameters: list[np.ndarray],
    client: ClientArrays,
    *,
    hidden: tuple[int, ...],
    epochs: int,
    lr: float,
    batch_size: int,
    proximal_mu: float = 0.0,
    seed: int = 0,
    device: str = "cpu",
) -> FedResidualMLP:
    set_seed(seed)
    model = FedResidualMLP(len(client.feature_cols), hidden=hidden, device=device)
    model.set_parameters(parameters)
    model.fit_arrays(
        client.x_train,
        client.y_train,
        client.base_train,
        scaler=client.scaler,
        global_params=parameters,
        config=TrainConfig(
            local_epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            proximal_mu=proximal_mu,
            device=device,
        ),
    )
    return model


def ditto_join(
    parameters: list[np.ndarray],
    donors: dict[str, ClientArrays],
    target: ClientArrays,
    *,
    hidden: tuple[int, ...],
    rounds: int,
    epochs: int,
    personal_epochs: int,
    lr: float,
    strength: float,
    batch_size: int,
    seed: int,
) -> tuple[FedResidualMLP, dict]:
    if target.ba_id in donors:
        raise ValueError("The target must be absent from donor pretraining")
    set_seed(seed)
    clients = {**donors, target.ba_id: target}
    _, meta, local = run_fl_inprocess(
        clients,
        strategy="ditto",
        num_rounds=rounds,
        hidden=hidden,
        device="cpu",
        fit_config={
            "local_epochs": epochs,
            "ditto_local_epochs": personal_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "ditto_lambda": strength,
        },
        seed=seed,
        initial_parameters=parameters,
        initial_local_params={ba: parameters for ba in clients},
    )
    model = FedResidualMLP(len(target.feature_cols), hidden=hidden, device="cpu")
    model.set_parameters(local[target.ba_id])
    return model, meta
