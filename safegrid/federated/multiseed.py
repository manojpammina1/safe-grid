"""Multi-seed aggregation for FL experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from safegrid.evaluation.stats import mean_std_across_seeds


@dataclass
class FLMultiSeedResult:
    seeds: list[int] = field(default_factory=list)
    per_seed: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "seeds": self.seeds,
            "summary": self.summary,
            "per_seed": self.per_seed,
        }


def _extract_federated_pooled(payload: dict[str, Any]) -> dict[str, float]:
    fed = payload.get("results", {}).get("federated", {})
    test = fed.get("test", {})
    return dict(test.get("pooled", {}))


def _extract_regime_pooled(payload: dict[str, Any], regime: str) -> dict[str, float]:
    if regime == "federated":
        return _extract_federated_pooled(payload)
    pooled = payload.get("results", {}).get(regime, {}).get("pooled", {})
    return dict(pooled) if pooled else {}


def aggregate_fl_multiseed(
    per_seed: list[dict[str, Any]],
    *,
    regime: str = "federated",
) -> dict[str, dict[str, float]]:
    if not per_seed:
        return {}
    pooled_list = [_extract_regime_pooled(p, regime) for p in per_seed]
    pooled_list = [p for p in pooled_list if p]
    if not pooled_list:
        return {}
    metric_names = set(pooled_list[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for name in sorted(metric_names):
        values = [p[name] for p in pooled_list if name in p]
        if values:
            m, s = mean_std_across_seeds(values)
            summary[name] = {"mean": m, "std": s, "n_seeds": len(values)}
    if regime == "federated":
        fairness_vals = [
            p.get("results", {}).get("fairness", {}).get("frac_clients_beat_local")
            for p in per_seed
        ]
        fairness_vals = [v for v in fairness_vals if v is not None]
        if fairness_vals:
            m, s = mean_std_across_seeds(fairness_vals)
            summary["frac_clients_beat_local"] = {"mean": m, "std": s, "n_seeds": len(fairness_vals)}
    return summary
