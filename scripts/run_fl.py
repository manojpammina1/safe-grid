"""Phase 3 — federated learning entry point (Flower simulation)."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from safegrid.config.logging_config import get_logger, setup_logging_from_cfg
from safegrid.federated.runner import run_fl_experiment

logger = get_logger("scripts.run_fl")


@hydra.main(
    version_base=None,
    config_path="../configs/experiments",
    config_name="eia930_fl_mlp_smoke",
)
def main(cfg: DictConfig) -> None:
    log_file = setup_logging_from_cfg(cfg)
    logger.info("FL config:\n%s", OmegaConf.to_yaml(cfg))
    if log_file:
        logger.info("Log file: %s", log_file)
    root = Path(__file__).resolve().parents[1]
    run_fl_experiment(cfg, root=root)
    logger.info("FL experiment finished")


if __name__ == "__main__":
    main()
