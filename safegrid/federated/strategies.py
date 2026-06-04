"""Flower strategy factory for Phase 3."""

from __future__ import annotations

from flwr.common import Parameters
from flwr.common.parameter import ndarrays_to_parameters
from flwr.server.strategy import FedAdam, FedAvg, FedProx, Strategy

from safegrid.models.fed_residual_mlp import FedResidualMLP, get_parameters_ndarrays


def _initial_parameters(model: FedResidualMLP) -> Parameters:
    return ndarrays_to_parameters(get_parameters_ndarrays(model.model))


def build_strategy(
    name: str,
    *,
    model: FedResidualMLP,
    fraction_fit: float = 1.0,
    fraction_evaluate: float = 1.0,
    min_fit_clients: int = 2,
    min_evaluate_clients: int = 2,
    min_available_clients: int = 2,
    proximal_mu: float = 0.01,
    fedadam_eta: float = 1e-2,
    fedadam_eta_l: float = 1e-2,
    fedadam_beta_1: float = 0.9,
    fedadam_beta_2: float = 0.99,
    fedadam_tau: float = 1e-9,
) -> Strategy:
    init_params = _initial_parameters(model)
    common = dict(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=min_fit_clients,
        min_evaluate_clients=min_evaluate_clients,
        min_available_clients=min_available_clients,
        initial_parameters=init_params,
    )
    key = name.lower().replace("-", "_")
    if key in ("fedavg", "fed_avg"):
        return FedAvg(**common)
    if key in ("fedprox", "fed_prox"):
        return FedProx(proximal_mu=proximal_mu, **common)
    if key in ("fedadam", "fed_adam"):
        return FedAdam(
            eta=fedadam_eta,
            eta_l=fedadam_eta_l,
            beta_1=fedadam_beta_1,
            beta_2=fedadam_beta_2,
            tau=fedadam_tau,
            **common,
        )
    if key == "ditto":
        from safegrid.federated.strategies.ditto import DittoFedAvg as DittoStrategy

        return DittoStrategy(proximal_mu=proximal_mu, **common)
    raise ValueError(f"Unknown FL strategy: {name}")
