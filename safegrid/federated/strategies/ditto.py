"""Ditto-style personalization: clients keep local weights; server aggregates global model."""

from __future__ import annotations

from flwr.server.strategy import FedProx


class DittoFedAvg(FedProx):
    """FedProx server; clients apply Ditto local personalization (see LoadForecastClient)."""

    def __repr__(self) -> str:
        return f"DittoFedAvg(proximal_mu={self.proximal_mu})"
