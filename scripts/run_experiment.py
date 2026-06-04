"""Run a forecasting experiment from Hydra config."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from safegrid.config.logging_config import get_logger, log_step, setup_logging_from_cfg

logger = get_logger("scripts.run_experiment")


def _model_factory(name: str):
    from safegrid.models.naive import (
        EIADayAheadForecast,
        EmpiricalResidualQuantileWrapper,
        SameHourYesterday,
        SeasonalNaive168,
    )

    registry = {
        "seasonal_naive_168": SeasonalNaive168,
        "same_hour_yesterday": SameHourYesterday,
        "eia_day_ahead": EIADayAheadForecast,
    }
    if name == "lightgbm_quantile":
        from safegrid.models.lightgbm_model import LightGBMQuantileForecaster

        def factory():
            return LightGBMQuantileForecaster()

        return factory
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

    with log_step(logger, "load_data", path=str(data_path)):
        if bool(cfg.data.get("featured", False)):
            df = pd.read_parquet(data_path)
        else:
            from safegrid.data.builder import load_or_build

            df = load_or_build(data_path, n_days=int(cfg.data.n_days), seed=int(cfg.data.seed))
    logger.info("Loaded %s rows from %s", len(df), data_path)

    train, val, test = chronological_splits(
        df, train_end=cfg.splits.train_end, val_end=cfg.splits.val_end
    )
    logger.info(
        "Splits: train=%s val=%s test=%s rows",
        len(train),
        len(val),
        len(test),
    )

    quantiles = list(cfg.experiment.quantiles)
    wandb_project = (
        cfg.tracking.get("project") or wandb_settings()["project"] or "safegrid-research"
    )
    wandb_enabled = bool(cfg.tracking.enabled)

    out_dir = root / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds_cfg = cfg.experiment.get("seeds")
    if seeds_cfg is not None:
        seeds = [int(s) for s in seeds_cfg]
        logger.info("Multi-seed experiment: model=%s seeds=%s", cfg.experiment.model, seeds)
        with log_step(logger, "multiseed_train", n_seeds=len(seeds)):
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
        logger.info("Multi-seed summary: %s", result.summary)
        logger.info("Wrote %s", out_file)
        return payload

    model = _get_model(cfg.experiment.model)
    seed = int(cfg.experiment.seed)
    logger.info("Single experiment: model=%s seed=%s", cfg.experiment.model, seed)
    with log_step(logger, "train_eval", model=cfg.experiment.model, seed=seed):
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
    logger.info("Metrics: %s", result.metrics)
    logger.info("Conformal coverage: %.3f", result.conformal_coverage)
    logger.info("Wrote %s", out_file)
    return payload


@hydra.main(
    version_base=None,
    config_path="../configs/experiments",
    config_name="phase0_sample_1mo_reproduce",
)
def main(cfg: DictConfig) -> None:
    setup_logging_from_cfg(cfg)
    logger.info("Experiment config:\n%s", OmegaConf.to_yaml(cfg))
    run_experiment(cfg)
    logger.info("Experiment finished")


if __name__ == "__main__":
    main()
