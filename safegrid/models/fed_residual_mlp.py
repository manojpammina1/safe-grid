"""FedResidualMLP: demand_forecast + MLP(features) for Phase 3 FL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from safegrid.evaluation.metrics import compute_all_point_metrics, mae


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
    """PyTorch residual forecaster: y_hat = demand_forecast + MLP(x)."""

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
    ) -> float:
        cfg = config or TrainConfig()
        self.model.train()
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
        for _ in range(cfg.local_epochs):
            for xb, yb, bb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                bb = bb.to(self.device)
                opt.zero_grad()
                residual = self.model(xb)
                pred = bb + residual
                loss = nn.functional.mse_loss(pred, yb)
                if global_tensors is not None:
                    prox = 0.0
                    for local_w, global_w in zip(self.model.parameters(), global_tensors):
                        prox = prox + torch.sum((local_w - global_w) ** 2)
                    loss = loss + (cfg.proximal_mu / 2.0) * prox
                loss.backward()
                opt.step()
                last_loss = float(loss.detach().cpu())
        return last_loss

    def predict_arrays(
        self,
        x: np.ndarray,
        base: np.ndarray,
    ) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32, device=self.device)
            residual = self.model(xt).cpu().numpy()
        return base + residual

    def evaluate_arrays(
        self,
        x: np.ndarray,
        y: np.ndarray,
        base: np.ndarray,
    ) -> tuple[float, dict[str, float]]:
        pred = self.predict_arrays(x, base)
        metrics = compute_all_point_metrics(y, pred)
        return mae(y, pred), metrics
