"""Multi-seed FL experiment."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from safegrid.config.logging_config import get_logger, setup_logging_from_cfg
from safegrid.federated.runner import run_fl_multiseed

logger = get_logger("scripts.run_fl_multiseed")


@hydra.main(
    version_base=None,
    config_path="../configs/experiments",
    config_name="eia930_fl_mlp_fedavg_multiseed",
)
def main(cfg: DictConfig) -> None:
    log_file = setup_logging_from_cfg(cfg)
    logger.info("FL multiseed config:\n%s", OmegaConf.to_yaml(cfg))
    if log_file:
        logger.info("Log file: %s", log_file)
    root = Path(__file__).resolve().parents[1]
    run_fl_multiseed(cfg, root=root)
    logger.info("FL multiseed finished")


if __name__ == "__main__":
    main()
