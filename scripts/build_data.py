"""Build dataset parquet from Hydra config."""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from safegrid.config.logging_config import get_logger, setup_logging_from_cfg

logger = get_logger("scripts.build_data")


def run_build(cfg: DictConfig) -> Path:
    from safegrid.config.env import load_dotenv
    from safegrid.data.builder import build_from_config

    load_dotenv()
    root = Path(__file__).resolve().parents[1]
    return build_from_config(cfg, root=root)


@hydra.main(version_base=None, config_path="../configs/data", config_name="sample_1mo")
def main(cfg: DictConfig) -> None:
    setup_logging_from_cfg(cfg)
    logger.info("Config:\n%s", OmegaConf.to_yaml(cfg))
    run_build(cfg)
    logger.info("Build finished")


def main_with_cfg(cfg: DictConfig) -> Path:
    """Programmatic entry (Makefile / reproduce script)."""
    setup_logging_from_cfg(cfg)
    return run_build(cfg)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        raise SystemExit("Usage: python scripts/build_data.py --config-name eia930_v1")
