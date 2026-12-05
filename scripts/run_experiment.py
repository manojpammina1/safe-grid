"""Run a forecasting experiment from Hydra config."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from safegrid.config.logging_config import get_logger, log_step, setup_logging_from_cfg

logger = get_logger("scripts.run_experiment")


def _model_factory(name: str, seed: int = 0, experiment_cfg: dict | None = None):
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
            return LightGBMQuantileForecaster(random_state=seed)

        return factory
    if name == "per_ba_ets":
        from safegrid.models.sarimax import PerBAExponentialSmoothing

        def factory():
            return PerBAExponentialSmoothing()

        return factory
    if name == "nhits_smoke":
        from safegrid.models.nhits import NHITSSmokeForecaster

        def factory():
            return NHITSSmokeForecaster(random_state=seed)

        return factory
    if name == "nhits":
        from safegrid.models.nhits import NHITSForecaster

        nh = (experiment_cfg or {}).get("nhits", {}) if experiment_cfg else {}

        def factory():
            return NHITSForecaster(
                random_state=seed,
                max_steps=int(nh.get("max_steps", 500)),
                input_size=int(nh.get("input_size", 168)),
                h=int(nh.get("h", 24)),
                rolling_refit=bool(nh.get("rolling_refit", True)),
                rolling_max_steps=int(nh.get("rolling_max_steps", 50)),
            )

        return factory
    if name == "chronos_zero_shot":
        from safegrid.models.chronos import ChronosZeroShotForecaster

        ch = (experiment_cfg or {}).get("chronos", {}) if experiment_cfg else {}

        def factory():
            return ChronosZeroShotForecaster(
                model_id=str(ch.get("model_id", "amazon/chronos-t5-small")),
                context_length=int(ch.get("context_length", 512)),
                num_samples=int(ch.get("num_samples", 10)),
            )

        return factory
    if name not in registry:
        raise ValueError(f"Unknown model: {name}. Available: {list(registry)}")

    def factory():
        return EmpiricalResidualQuantileWrapper(registry[name]())

    return factory


def _get_model(name: str, seed: int = 0, experiment_cfg: dict | None = None):
    return _model_factory(name, seed=seed, experiment_cfg=experiment_cfg)()


def run_experiment(cfg: DictConfig, *, log_file: str | None = None) -> dict:
    import time

    from safegrid.config.env import load_dotenv, wandb_settings
    from safegrid.config.run_manifest import ManifestRecorder, RunManifest
    from safegrid.data.builder import chronological_splits, load_or_build
    from safegrid.evaluation.multiseed import run_multiseed_experiment
    from safegrid.training.trainer import run_single_experiment

    load_dotenv()
    root = Path(__file__).resolve().parents[1]
    data_path = root / cfg.data.output_path
    out_dir = root / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = RunManifest(
        experiment_name=str(cfg.experiment.get("name", "unknown")),
        model=str(cfg.experiment.model),
        config_name=str(cfg.experiment.get("name", "")),
        output_dir=str(out_dir),
        log_file=log_file,
    )

    with ManifestRecorder(manifest, out_dir) as mf:
        t_load = time.perf_counter()
        with log_step(logger, "load_data", path=str(data_path)):
            if bool(cfg.data.get("featured", False)):
                df = pd.read_parquet(data_path)
            else:
                from safegrid.data.builder import load_or_build

                df = load_or_build(data_path, n_days=int(cfg.data.n_days), seed=int(cfg.data.seed))
        mf.add_step("load_data", time.perf_counter() - t_load, rows=len(df))
        logger.info("Loaded %s rows from %s", len(df), data_path)

        train, val, test = chronological_splits(
            df, train_end=cfg.splits.train_end, val_end=cfg.splits.val_end
        )
        mf.data = {
            "path": str(data_path),
            "rows": len(df),
            "train_rows": len(train),
            "val_rows": len(val),
            "test_rows": len(test),
            "n_bas": int(df["ba_id"].nunique()) if "ba_id" in df.columns else None,
        }
        logger.info(
            "Splits: train=%s val=%s test=%s rows",
            len(train),
            len(val),
            len(test),
        )

        quantiles = list(cfg.experiment.quantiles)
        exp_cfg = OmegaConf.to_container(cfg.experiment, resolve=True)
        if not isinstance(exp_cfg, dict):
            exp_cfg = {}
        wandb_project = (
            cfg.tracking.get("project") or wandb_settings()["project"] or "safegrid-research"
        )
        wandb_enabled = bool(cfg.tracking.enabled)

        seeds_cfg = cfg.experiment.get("seeds")
        if seeds_cfg is not None:
            seeds = [int(s) for s in seeds_cfg]
            logger.info("Multi-seed experiment: model=%s seeds=%s", cfg.experiment.model, seeds)
            t_ms = time.perf_counter()
            with log_step(logger, "multiseed_train", n_seeds=len(seeds)):
                result = run_multiseed_experiment(
                    model_factory=lambda s: _model_factory(
                        cfg.experiment.model, seed=s, experiment_cfg=exp_cfg
                    )(),
                    train_df=train,
                    val_df=val,
                    test_df=test,
                    seeds=seeds,
                    quantiles=quantiles,
                    wandb_project=wandb_project,
                    wandb_enabled=wandb_enabled,
                )
            mf.add_step("multiseed_train", time.perf_counter() - t_ms, n_seeds=len(seeds))
            payload = result.to_dict()
            mf.metrics = result.summary
            out_file = out_dir / "metrics_multiseed.json"
            out_file.write_text(json.dumps(payload, indent=2))
            logger.info("Multi-seed summary: %s", result.summary)
            logger.info("Wrote %s", out_file)
            return payload

        seed = int(cfg.experiment.seed)
        model = _get_model(cfg.experiment.model, seed=seed, experiment_cfg=exp_cfg)
        logger.info("Single experiment: model=%s seed=%s", cfg.experiment.model, seed)
        t_run = time.perf_counter()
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
        mf.add_step("train_eval", time.perf_counter() - t_run, seed=seed)

        out_file = out_dir / f"metrics_seed{seed}.json"
        payload = {
            "config": OmegaConf.to_container(cfg, resolve=True),
            "metrics": result.metrics,
            "conformal_coverage": result.conformal_coverage,
            "seed": result.seed,
        }
        mf.metrics = result.metrics
        out_file.write_text(json.dumps(payload, indent=2))
        logger.info("Metrics: %s", result.metrics)
        if result.conformal_coverage is not None:
            logger.info("Conformal coverage: %.3f", result.conformal_coverage)
        else:
            logger.info("Conformal coverage: skipped (rolling deep model)")
        logger.info("Wrote %s", out_file)
        return payload


@hydra.main(
    version_base=None,
    config_path="../configs/experiments",
    config_name="phase0_sample_1mo_reproduce",
)
def main(cfg: DictConfig) -> None:
    log_file = setup_logging_from_cfg(cfg)
    logger.info("Experiment config:\n%s", OmegaConf.to_yaml(cfg))
    if log_file:
        logger.info("Progress log file: %s", log_file)
    run_experiment(cfg, log_file=log_file)
    logger.info("Experiment finished")


if __name__ == "__main__":
    main()
