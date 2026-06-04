"""Multi-seed experiment aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field

from safegrid.evaluation.stats import mean_std_across_seeds
from safegrid.training.trainer import TrainResult, run_single_experiment


@dataclass
class MultiSeedResult:
    seeds: list[int] = field(default_factory=list)
    per_seed: list[TrainResult] = field(default_factory=list)
    summary: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "seeds": self.seeds,
            "summary": self.summary,
            "per_seed": [
                {
                    "seed": r.seed,
                    "metrics": r.metrics,
                    "conformal_coverage": r.conformal_coverage,
                }
                for r in self.per_seed
            ],
        }


def aggregate_metrics(per_seed: list[TrainResult]) -> dict[str, dict[str, float]]:
    """Compute mean ± std for each metric across seeds."""
    if not per_seed:
        return {}

    metric_names = set(per_seed[0].metrics.keys())
    summary: dict[str, dict[str, float]] = {}

    for name in sorted(metric_names):
        values = [r.metrics[name] for r in per_seed]
        m, s = mean_std_across_seeds(values)
        summary[name] = {"mean": m, "std": s, "n_seeds": len(values)}

    cov_values = [r.conformal_coverage for r in per_seed if r.conformal_coverage is not None]
    if cov_values:
        m, s = mean_std_across_seeds(cov_values)
        summary["conformal_coverage"] = {"mean": m, "std": s, "n_seeds": len(cov_values)}

    return summary


def run_multiseed_experiment(
    model_factory,
    train_df,
    val_df,
    test_df,
    seeds: list[int],
    **kwargs,
) -> MultiSeedResult:
    """Run the same experiment across multiple seeds and aggregate."""
    per_seed: list[TrainResult] = []
    for seed in seeds:
        model = model_factory()
        result = run_single_experiment(
            model=model,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            seed=seed,
            **kwargs,
        )
        per_seed.append(result)

    return MultiSeedResult(
        seeds=list(seeds),
        per_seed=per_seed,
        summary=aggregate_metrics(per_seed),
    )
