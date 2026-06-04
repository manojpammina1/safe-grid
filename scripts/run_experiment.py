"""Run a forecasting experiment from Hydra config."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf


def _model_factory(name: str):
    from safegrid.models.naive import (
        EmpiricalResidualQuantileWrapper,
        SameHourYesterday,
        SeasonalNaive168,
    )

    registry = {
        "seasonal_naive_168": SeasonalNaive168,
        "same_hour_yesterday": SameHourYesterday,
    }
    if name not in registry:
        raise ValueError(f"Unknown model: {name}. Available: {list(registry)}")

    def factory():
        return EmpiricalResidualQuantileWrapper(registry[name]())

    return factory


def _get_model(name: str):
    return _model_factory(name)()


def run_experiment(cfg: DictConfig) -> dict:
    from safegrid.config.env import load_dotenv, wandb_settings
    from safegrid.data.builder import chronological_splits, load_or_build
    from safegrid.evaluation.multiseed import run_multiseed_experiment
    from safegrid.training.trainer import run_single_experiment

    load_dotenv()
    root = Path(__file__).resolve().parents[1]
    data_path = root / cfg.data.output_path
    df = load_or_build(data_path, n_days=int(cfg.data.n_days), seed=int(cfg.data.seed))

    train, val, test = chronological_splits(
        df, train_end=cfg.splits.train_end, val_end=cfg.splits.val_end
    )

    quantiles = list(cfg.experiment.quantiles)
    wandb_project = cfg.tracking.get("project") or wandb_settings()["project"] or "safegrid-research"
    wandb_enabled = bool(cfg.tracking.enabled)

    out_dir = root / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds_cfg = cfg.experiment.get("seeds")
    if seeds_cfg is not None:
        seeds = [int(s) for s in seeds_cfg]
        result = run_multiseed_experiment(
            model_factory=_model_factory(cfg.experiment.model),
            train_df=train,
            val_df=val,
            test_df=test,
            seeds=seeds,
            quantiles=quantiles,
            wandb_project=wandb_project,
            wandb_enabled=wandb_enabled,
        )
        payload = result.to_dict()
        out_file = out_dir / "metrics_multiseed.json"
        out_file.write_text(json.dumps(payload, indent=2))
        print(f"Multi-seed summary: {result.summary}")
        print(f"Wrote {out_file}")
        return payload

    model = _get_model(cfg.experiment.model)
    seed = int(cfg.experiment.seed)
    result = run_single_experiment(
        model=model,
        train_df=train,
        val_df=val,
        test_df=test,
        seed=seed,
        quantiles=quantiles,
        wandb_project=wandb_project,
        wandb_enabled=wandb_enabled,
    )

    out_file = out_dir / f"metrics_seed{seed}.json"
    payload = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "metrics": result.metrics,
        "conformal_coverage": result.conformal_coverage,
        "seed": result.seed,
    }
    out_file.write_text(json.dumps(payload, indent=2))
    print(f"Metrics: {result.metrics}")
    print(f"Conformal coverage: {result.conformal_coverage:.3f}")
    print(f"Wrote {out_file}")
    return payload


@hydra.main(version_base=None, config_path="../configs/experiments", config_name="reproduce")
def main(cfg: DictConfig) -> None:
    run_experiment(cfg)
    print(OmegaConf.to_yaml(cfg))


if __name__ == "__main__":
    main()
