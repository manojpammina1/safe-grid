"""Record-level DP-SGD on centralized FedResidualMLP (Opacus)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from safegrid.evaluation.metrics import compute_all_point_metrics
from safegrid.models.fed_residual_mlp import FedResidualMLP, TrainConfig


@dataclass
class DPSGDConfig:
    target_epsilon: float = 1.0
    target_delta: float = 1e-5
    max_grad_norm: float = 1.0
    epochs: int = 1
    batch_size: int = 256
    lr: float = 1e-3
    seed: int = 0


def train_centralized_dp_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    base_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    base_test: np.ndarray,
    *,
    n_features: int,
    hidden: tuple[int, ...] = (64, 32),
    device: str = "cpu",
    dp: DPSGDConfig | None = None,
) -> dict:
    """Train pooled MLP with Opacus PrivacyEngine; evaluate on test."""
    from opacus import PrivacyEngine
    from opacus.validators import ModuleValidator

    dp = dp or DPSGDConfig()
    torch.manual_seed(dp.seed)
    residuals = torch.tensor(y_train - base_train, dtype=torch.float32)
    ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32), residuals)
    loader = DataLoader(ds, batch_size=dp.batch_size, shuffle=True)

    model = FedResidualMLP(n_features, hidden=hidden, device=device)
    ModuleValidator.fix(model.model)
    ModuleValidator.validate(model.model, strict=False)
    opt = torch.optim.Adam(model.model.parameters(), lr=dp.lr)
    privacy_engine = PrivacyEngine()
    model.model, opt, loader = privacy_engine.make_private_with_epsilon(
        module=model.model,
        optimizer=opt,
        data_loader=loader,
        target_epsilon=dp.target_epsilon,
        target_delta=dp.target_delta,
        epochs=dp.epochs,
        max_grad_norm=dp.max_grad_norm,
    )

    for _ in range(dp.epochs):
        model.model.train()
        for xb, rb in loader:
            xb = xb.to(model.device)
            rb = rb.to(model.device)
            opt.zero_grad()
            pred_res = model.model(xb)
            loss = torch.nn.functional.mse_loss(pred_res, rb)
            loss.backward()
            opt.step()

    eps = float(privacy_engine.accountant.get_epsilon(delta=dp.target_delta))
    pred = model.predict_arrays(x_test, base_test)
    metrics = compute_all_point_metrics(y_test, pred)
    return {
        "metrics": metrics,
        "realized_epsilon": eps,
        "target_epsilon": dp.target_epsilon,
        "target_delta": dp.target_delta,
        "max_grad_norm": dp.max_grad_norm,
    }
