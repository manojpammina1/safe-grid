"""Flower NumPyClient for FedResidualMLP per balancing authority."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from flwr.client import NumPyClient
from flwr.common import Context

from safegrid.federated.partitions import ClientArrays
from safegrid.models.fed_residual_mlp import (
    FedResidualMLP,
    TrainConfig,
    parameter_bytes,
)


class LoadForecastClient(NumPyClient):
    def __init__(
        self,
        arrays: ClientArrays,
        *,
        hidden: tuple[int, ...] = (64, 32),
        device: str = "cpu",
        mode: str = "federated",
        local_params: list[np.ndarray] | None = None,
    ) -> None:
        self.arrays = arrays
        self.ba_id = arrays.ba_id
        self.hidden = hidden
        self.device = device
        self.mode = mode
        self.model = FedResidualMLP(len(arrays.feature_cols), hidden=hidden, device=device)
        self._global_params: list[np.ndarray] | None = None
        self._upload_params: list[np.ndarray] | None = None
        self._local_params = local_params

    def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
        if self._upload_params is not None:
            return self._upload_params
        return self.model.get_parameters()

    def fit(
        self,
        parameters: list[np.ndarray],
        config: dict[str, Any],
    ) -> tuple[list[np.ndarray], int, dict[str, float]]:
        t0 = time.perf_counter()
        self._global_params = [p.copy() for p in parameters]
        self.model.set_parameters(parameters)

        train_cfg = TrainConfig(
            local_epochs=int(config.get("local_epochs", 1)),
            batch_size=int(config.get("batch_size", 256)),
            lr=float(config.get("lr", 1e-3)),
            proximal_mu=0.0 if self.mode == "ditto" else float(config.get("proximal_mu", 0.0)),
            device=str(self.device),
        )
        loss = self.model.fit_arrays(
            self.arrays.x_train,
            self.arrays.y_train,
            self.arrays.base_train,
            global_params=self._global_params,
            config=train_cfg,
            scaler=self.arrays.scaler,
        )
        out_params = self.model.get_parameters()
        if self.mode == "ditto":
            # CPU parameters can alias the model, so save the server upload
            # before loading or updating the persistent personalized model.
            out_params = [p.copy() for p in out_params]
            self._upload_params = out_params
            personal_cfg = TrainConfig(
                local_epochs=int(config.get("ditto_local_epochs", 1)),
                batch_size=train_cfg.batch_size,
                lr=float(config.get("ditto_lr", train_cfg.lr)),
                proximal_mu=float(config.get("ditto_lambda", 0.01)),
                device=str(self.device),
            )
            # Ditto (Li et al., 2021) carries each personalized model across rounds
            # while anchoring its next update to the current global broadcast.
            if self._local_params is not None:
                self.model.set_parameters(self._local_params)
            self.model.fit_arrays(
                self.arrays.x_train,
                self.arrays.y_train,
                self.arrays.base_train,
                global_params=self._global_params,
                config=personal_cfg,
                scaler=self.arrays.scaler,
            )
            self._local_params = [p.copy() for p in self.model.get_parameters()]

        metrics = {
            "train_loss": float(loss),
            "train_sec": round(time.perf_counter() - t0, 4),
            "ba_id": self.ba_id,
            "bytes_up": float(parameter_bytes(out_params)),
            "n_train": float(self.arrays.n_train),
        }
        return out_params, self.arrays.n_train, metrics

    def evaluate(
        self,
        parameters: list[np.ndarray],
        config: dict[str, Any],
    ) -> tuple[float, int, dict[str, float]]:
        if self.mode == "ditto" and self._local_params is not None:
            self.model.set_parameters(self._local_params)
        else:
            self.model.set_parameters(parameters)
        loss, metrics = self.model.evaluate_arrays(
            self.arrays.x_test,
            self.arrays.y_test,
            self.arrays.base_test,
            scaler=self.arrays.scaler,
        )
        metrics["ba_id"] = self.ba_id
        metrics["mae"] = metrics["mae"]
        return float(loss), len(self.arrays.y_test), metrics


def client_fn_factory(
    clients: dict[str, ClientArrays],
    *,
    hidden: tuple[int, ...],
    device: str,
    mode: str,
):
    bas = sorted(clients.keys())

    def client_fn(context: Context) -> Any:
        cid = int(context.node_config.get("partition-id", context.node_id))
        ba = bas[cid % len(bas)]
        return LoadForecastClient(
            clients[ba],
            hidden=hidden,
            device=device,
            mode=mode,
        ).to_client()

    return client_fn
