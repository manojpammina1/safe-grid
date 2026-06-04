"""Multi-seed experiment aggregation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from safegrid.config.logging_config import get_logger, log_progress, log_step
from safegrid.evaluation.stats import mean_std_across_seeds
from safegrid.training.trainer import TrainResult, run_single_experiment

logger = get_logger("evaluation.multiseed")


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
    logger.info("Multi-seed run: %s seeds", len(seeds))
    per_seed: list[TrainResult] = []
    t0 = time.perf_counter()
    for i, seed in enumerate(seeds, start=1):
        log_progress(logger, i, len(seeds), f"seed={seed}")
        with log_step(logger, "multiseed_seed", seed=seed, index=f"{i}/{len(seeds)}"):
            model = model_factory(seed)
            result = run_single_experiment(
                model=model,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                seed=seed,
                **kwargs,
            )
            per_seed.append(result)

    elapsed = time.perf_counter() - t0
    summary = aggregate_metrics(per_seed)
    logger.info("Multi-seed aggregate (%.1fs total): %s", elapsed, summary)
    return MultiSeedResult(
        seeds=list(seeds),
        per_seed=per_seed,
        summary=aggregate_metrics(per_seed),
    )
