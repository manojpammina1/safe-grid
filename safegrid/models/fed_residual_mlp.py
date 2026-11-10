"""FedResidualMLP: seasonal baseline plus a learned residual."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from safegrid.evaluation.metrics import compute_all_point_metrics, mae

if TYPE_CHECKING:
    from safegrid.federated.scaling import ResidualScaler


def parameter_bytes(arrays: list[np.ndarray]) -> int:
    return int(sum(a.nbytes for a in arrays))


def get_parameters_ndarrays(model: nn.Module) -> list[np.ndarray]:
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def set_parameters_ndarrays(model: nn.Module, parameters: list[np.ndarray]) -> None:
    state = model.state_dict()
    if len(parameters) != len(state):
        raise ValueError(f"Expected {len(state)} arrays, got {len(parameters)}")
    new_state = {
        k: torch.tensor(v, dtype=state[k].dtype, device=state[k].device)
        for k, v in zip(state.keys(), parameters, strict=True)
    }
    model.load_state_dict(new_state, strict=True)


class ResidualMLP(nn.Module):
    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 32)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_features
        for h in hidden:
            layers.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class TrainConfig:
    local_epochs: int = 1
    batch_size: int = 256
    lr: float = 1e-3
    proximal_mu: float = 0.0
    device: str = "cpu"


class FedResidualMLP:
    """Forecast load from a baseline and an MLP in scaled residual space."""

    name = "fed_residual_mlp"

    def __init__(
        self,
        n_features: int,
        hidden: tuple[int, ...] = (64, 32),
        *,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = ResidualMLP(n_features, hidden=hidden).to(self.device)

    def get_parameters(self) -> list[np.ndarray]:
        return get_parameters_ndarrays(self.model)

    def set_parameters(self, parameters: list[np.ndarray]) -> None:
        set_parameters_ndarrays(self.model, parameters)

    def fit_arrays(
        self,
        x: np.ndarray,
        y: np.ndarray,
        base: np.ndarray,
        *,
        global_params: list[np.ndarray] | None = None,
        config: TrainConfig | None = None,
        scaler: ResidualScaler | None = None,
        after_epoch: Callable[[int], bool] | None = None,
    ) -> float:
        cfg = config or TrainConfig()
        self.model.train()
        if scaler is not None:
            x_in = scaler.norm_x(x)
            r_tgt = scaler.norm_r(y, base)
            ds = TensorDataset(
                torch.tensor(x_in, dtype=torch.float32),
                torch.tensor(r_tgt, dtype=torch.float32),
            )
        else:
            ds = TensorDataset(
                torch.tensor(x, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32),
                torch.tensor(base, dtype=torch.float32),
            )
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        global_tensors = None
        if global_params is not None and cfg.proximal_mu > 0:
            global_tensors = [
                torch.tensor(p, dtype=torch.float32, device=self.device) for p in global_params
            ]

        last_loss = 0.0
        for epoch in range(1, cfg.local_epochs + 1):
            self.model.train()
            for batch in loader:
                opt.zero_grad()
                if scaler is not None:
                    xb, rb = batch
                    xb = xb.to(self.device)
                    rb = rb.to(self.device)
                    pred_r = self.model(xb)
                    loss = nn.functional.mse_loss(pred_r, rb)
                else:
                    xb, yb, bb = batch
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    bb = bb.to(self.device)
                    pred = bb + self.model(xb)
                    loss = nn.functional.mse_loss(pred, yb)
                if global_tensors is not None:
                    prox = 0.0
                    for local_w, global_w in zip(self.model.parameters(), global_tensors):
                        prox = prox + torch.sum((local_w - global_w) ** 2)
                    loss = loss + (cfg.proximal_mu / 2.0) * prox
                loss.backward()
                opt.step()
                last_loss = float(loss.detach().cpu())
            if after_epoch is not None and not after_epoch(epoch):
                break
        return last_loss

    def fit_normalized_arrays(
        self,
        x_norm: np.ndarray,
        r_norm: np.ndarray,
        *,
        global_params: list[np.ndarray] | None = None,
        config: TrainConfig | None = None,
        after_epoch: Callable[[int], bool] | None = None,
    ) -> float:
        """Train on pre-normalized pooled data (centralized multi-BA)."""
        cfg = config or TrainConfig()
        self.model.train()
        ds = TensorDataset(
            torch.tensor(x_norm, dtype=torch.float32),
            torch.tensor(r_norm, dtype=torch.float32),
        )
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        global_tensors = None
        if global_params is not None and cfg.proximal_mu > 0:
            global_tensors = [
                torch.tensor(p, dtype=torch.float32, device=self.device) for p in global_params
            ]
        last_loss = 0.0
        for epoch in range(1, cfg.local_epochs + 1):
            self.model.train()
            for xb, rb in loader:
                xb = xb.to(self.device)
                rb = rb.to(self.device)
                opt.zero_grad()
                loss = nn.functional.mse_loss(self.model(xb), rb)
                if global_tensors is not None:
                    prox = sum(
                        torch.sum((lw - gw) ** 2)
                        for lw, gw in zip(self.model.parameters(), global_tensors, strict=True)
                    )
                    loss = loss + (cfg.proximal_mu / 2.0) * prox
                loss.backward()
                opt.step()
                last_loss = float(loss.detach().cpu())
            if after_epoch is not None and not after_epoch(epoch):
                break
        return last_loss

    def predict_arrays(
        self,
        x: np.ndarray,
        base: np.ndarray,
        *,
        scaler: ResidualScaler | None = None,
    ) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            if scaler is not None:
                x_n = torch.tensor(scaler.norm_x(x), dtype=torch.float32, device=self.device)
                r_norm = self.model(x_n).cpu().numpy()
                residual = scaler.denorm_r(r_norm)
            else:
                xt = torch.tensor(x, dtype=torch.float32, device=self.device)
                residual = self.model(xt).cpu().numpy()
            return base + residual

    def evaluate_arrays(
        self,
        x: np.ndarray,
        y: np.ndarray,
        base: np.ndarray,
        *,
        scaler: ResidualScaler | None = None,
    ) -> tuple[float, dict[str, float]]:
        pred = self.predict_arrays(x, base, scaler=scaler)
        metrics = compute_all_point_metrics(y, pred)
        return mae(y, pred), metrics
