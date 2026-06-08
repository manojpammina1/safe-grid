"""Tests for FL multiseed aggregation by regime."""

from __future__ import annotations

from safegrid.federated.multiseed import aggregate_fl_multiseed


def test_aggregate_fl_multiseed_local_regime():
    per_seed = [
        {"results": {"local": {"pooled": {"mae": 548.0, "rmse": 100.0}}}},
        {"results": {"local": {"pooled": {"mae": 552.0, "rmse": 102.0}}}},
    ]
    summary = aggregate_fl_multiseed(per_seed, regime="local")
    assert summary["mae"]["mean"] == 550.0
    assert summary["mae"]["n_seeds"] == 2
