"""Phase 4 — DP-FedAvg epsilon sweep."""

from __future__ import annotations

from pathlib import Path


def _preload_featured(cfg, root: Path):
    import pyarrow.parquet as pq

    path = root / cfg.data.output_path
    if "sample_1mo" in path.name.replace("\\", "/"):
        from safegrid.data.builder import build_sample_dataset
        from safegrid.federated.partitions import ensure_demand_forecast

        return ensure_demand_forecast(
            build_sample_dataset(n_days=31, seed=int(cfg.experiment.seed))
        )
    return pq.read_table(path).to_pandas()


def main(cfg) -> None:
    from omegaconf import DictConfig, OmegaConf

    from safegrid.config.logging_config import get_logger, setup_logging_from_cfg
    from safegrid.privacy.runner import run_dp_epsilon_sweep, run_dp_fl_experiment

    logger = get_logger("scripts.run_dp_sweep")
    root = Path(__file__).resolve().parents[1]
    preloaded_df = None
    if bool(cfg.privacy.get("run_sweep", False)):
        preloaded_df = _preload_featured(cfg, root)

    log_file = setup_logging_from_cfg(cfg)
    logger.info("DP config:\n%s", OmegaConf.to_yaml(cfg))
    if log_file:
        logger.info("Log file: %s", log_file)

    if bool(cfg.privacy.get("run_sweep", False)):
        run_dp_epsilon_sweep(cfg, root=root, df=preloaded_df)
    else:
        preloaded_df = preloaded_df or _preload_featured(cfg, root)
        run_dp_fl_experiment(cfg, root=root, df=preloaded_df)
    logger.info("DP run finished")


if __name__ == "__main__":
    import hydra
    from omegaconf import DictConfig

    @hydra.main(
        version_base=None,
        config_path="../configs/experiments",
        config_name="eia930_dp_fedavg_smoke",
    )
    def hydra_main(cfg: DictConfig) -> None:
        main(cfg)

    hydra_main()
