"""Validation checkpoints and matched neural training budgets for Paper B."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, isfinite
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from safegrid.config.forecast_task import get_forecast_task
from safegrid.data.holdout import read_development
from safegrid.evaluation.metrics import normalized_mae
from safegrid.federated.loop import run_fl_inprocess
from safegrid.federated.partitions import ClientArrays, build_all_clients
from safegrid.federated.runner import _models_from_global_params
from safegrid.models.fed_residual_mlp import FedResidualMLP, TrainConfig
from safegrid.training.seeds import set_seed


@dataclass(frozen=True)
class NeuralBudget:
    max_rounds: int
    epochs_per_round: int
    batch_size: int
    lr: float
    patience: int
    ditto_lambda: float
    ditto_personal_epochs: int
    hidden: tuple[int, ...]
    device: str = "cpu"

    @property
    def max_epochs(self) -> int:
        return self.max_rounds * self.epochs_per_round


def load_validation_cohort(
    root: Path, config_path: Path
) -> tuple[DictConfig, pd.DataFrame, dict[str, ClientArrays], NeuralBudget]:
    config = OmegaConf.load(config_path)
    data_config = OmegaConf.load(root / str(config.data_config))
    if data_config.tier != "T0":
        raise ValueError("The validation gate requires T0 data")
    dataset = root / str(data_config.output_path)
    metadata = read_development(dataset, ["split", "local_timestamp"])
    for split in ("train", "val"):
        dates = metadata.loc[metadata["split"] == split, "local_timestamp"].dt.normalize()
        start, end = data_config.splits[split]
        if dates.empty or not dates.between(start, end).all():
            raise PermissionError(f"Unexpected dates in development split {split}")
        if pd.Timestamp(end) >= pd.Timestamp("2025-01-01"):
            raise PermissionError("Holdout dates are prohibited in development data")

    task = get_forecast_task()
    features = list(task.tabular_features)
    frame = read_development(dataset, ["timestamp", "ba_id", "split", "demand", *features])
    frame = frame.dropna(subset=["demand", task.base_forecast]).copy()
    for col in ("demand_lag_24", "demand_lag_48"):
        frame[col] = frame[col].fillna(frame[task.base_forecast])
    clients = build_all_clients(
        frame, feature_cols=features, include_test=False, preassigned_splits=True
    )
    settings = OmegaConf.to_container(config.neural, resolve=True)
    settings["hidden"] = tuple(settings["hidden"])
    return config, frame, clients, NeuralBudget(**settings)


@dataclass
class _Selection:
    patience: int
    normalization: str = "validation"
    best_score: float = float("inf")
    selected: int = 0
    completed: int = 0
    params: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def check(
        self, step: int, models: dict[str, FedResidualMLP], clients: dict[str, ClientArrays]
    ) -> bool:
        self.completed = step
        scores = validation_nmae(models, clients, normalization=self.normalization)
        score = median(scores.values())
        if score < self.best_score:
            self.best_score = score
            self.selected = step
            self.params = {ba: [p.copy() for p in m.get_parameters()] for ba, m in models.items()}
        return step - self.selected < self.patience


def validation_nmae(
    models: dict[str, FedResidualMLP], clients: dict[str, ClientArrays],
    *, normalization: str = "validation",
) -> dict[str, float]:
    if normalization not in {"training", "validation"}:
        raise ValueError(f"Unknown nMAE normalization {normalization}")
    scores = {}
    for ba, arrays in clients.items():
        predicted = models[ba].predict_arrays(arrays.x_val, arrays.base_val, scaler=arrays.scaler)
        scores[ba] = normalized_mae(arrays.y_val, predicted)
        if normalization == "training":
            scores[ba] *= float(arrays.y_val.mean() / arrays.y_train.mean())
        if not isfinite(scores[ba]):
            raise ValueError(f"{ba}: nonfinite validation nMAE")
    return scores


def fit_validation_neural_arm(
    arm: str, clients: dict[str, ClientArrays], budget: NeuralBudget, *, seed: int,
    normalization: str = "validation",
) -> tuple[dict[str, FedResidualMLP], dict]:
    """Train within the common epoch cap and return the best validation checkpoint."""
    if budget.patience < 1 or budget.max_rounds < 1 or budget.epochs_per_round < 1:
        raise ValueError("Neural epoch cap and validation patience must be positive")
    if arm == "ditto" and not 0 < budget.ditto_personal_epochs < budget.epochs_per_round:
        raise ValueError("Ditto needs both passes within the common per-round epoch cap")
    set_seed(seed)
    hidden, device = budget.hidden, budget.device
    n_features = len(next(iter(clients.values())).feature_cols)
    train = TrainConfig(budget.max_epochs, budget.batch_size, budget.lr, device=device)
    batches = {ba: ceil(data.n_train / budget.batch_size) for ba, data in clients.items()}
    summary = {"epoch_cap_per_ba": budget.max_epochs, "batch_size": budget.batch_size}

    if arm == "local":
        models = {}
        selected = {}
        completed = {}
        for ba, data in clients.items():
            model = FedResidualMLP(n_features, hidden=hidden, device=device)
            selection = _Selection(budget.patience, normalization)
            model.fit_arrays(
                data.x_train, data.y_train, data.base_train, config=train, scaler=data.scaler,
                after_epoch=lambda step: selection.check(step, {ba: model}, {ba: data}),
            )
            model.set_parameters(selection.params[ba])
            models[ba] = model
            selected[ba] = selection.selected
            completed[ba] = selection.completed
        return models, {
            **summary,
            "selected_epochs": selected,
            "executed_epochs": completed,
            "gradient_steps": sum(batches[ba] * completed[ba] for ba in clients),
        }

    selection = _Selection(budget.patience, normalization)
    if arm == "centralized":
        x = np.concatenate([data.scaler.norm_x(data.x_train) for data in clients.values()])
        residual = np.concatenate([
            data.scaler.norm_r(data.y_train, data.base_train) for data in clients.values()
        ])
        model = FedResidualMLP(n_features, hidden=hidden, device=device)
        models = dict.fromkeys(clients, model)
        model.fit_normalized_arrays(
            x, residual, config=train,
            after_epoch=lambda step: selection.check(step, models, clients),
        )
        model.set_parameters(next(iter(selection.params.values())))
        return models, {
            **summary,
            "selected_epochs": selection.selected,
            "executed_epochs": selection.completed,
            "gradient_steps": ceil(len(x) / budget.batch_size) * selection.completed,
        }

    if arm not in {"fedavg", "ditto"}:
        raise ValueError(f"Unknown neural arm {arm}")
    personal = budget.ditto_personal_epochs if arm == "ditto" else 0

    def check_round(step, global_params, local_params):
        models = _models_from_global_params(
            clients, global_params, hidden=hidden, device=device, local_params_by_ba=local_params
        )
        return selection.check(step, models, clients)

    run_fl_inprocess(
        clients,
        strategy=arm,
        num_rounds=budget.max_rounds,
        hidden=hidden,
        device=device,
        fit_config={
            "batch_size": budget.batch_size,
            "lr": budget.lr,
            "local_epochs": budget.epochs_per_round - personal,
            "ditto_local_epochs": personal,
            "ditto_lambda": budget.ditto_lambda,
        },
        seed=seed,
        after_round=check_round,
    )
    models = _models_from_global_params(
        clients, next(iter(selection.params.values())), hidden=hidden, device=device,
        local_params_by_ba=selection.params,
    )
    return models, {
        **summary,
        "selected_round": selection.selected,
        "executed_rounds": selection.completed,
        "global_epochs_per_round": budget.epochs_per_round - personal,
        "personal_epochs_per_round": personal,
        "gradient_steps": sum(batches.values()) * selection.completed * budget.epochs_per_round,
    }
