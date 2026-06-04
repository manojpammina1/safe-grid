"""Phase 5 — FL communication compression sweep."""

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
    from omegaconf import OmegaConf

    from safegrid.config.logging_config import get_logger, setup_logging_from_cfg
    from safegrid.federated.compression_runner import (
        run_compression_fl_experiment,
        run_compression_method_sweep,
    )

    logger = get_logger("scripts.run_compression_sweep")
    root = Path(__file__).resolve().parents[1]
    preloaded_df = None
    if bool(cfg.compression.get("run_sweep", False)):
        preloaded_df = _preload_featured(cfg, root)

    log_file = setup_logging_from_cfg(cfg)
    logger.info("Compression config:\n%s", OmegaConf.to_yaml(cfg))
    if log_file:
        logger.info("Log file: %s", log_file)

    if bool(cfg.compression.get("run_sweep", False)):
        run_compression_method_sweep(cfg, root=root, df=preloaded_df)
    else:
        preloaded_df = preloaded_df or _preload_featured(cfg, root)
        run_compression_fl_experiment(cfg, root=root, df=preloaded_df)
    logger.info("Compression run finished")


if __name__ == "__main__":
    import hydra
    from omegaconf import DictConfig

    @hydra.main(
        version_base=None,
        config_path="../configs/experiments",
        config_name="eia930_fl_compression_smoke",
    )
    def hydra_main(cfg: DictConfig) -> None:
        main(cfg)

    hydra_main()
