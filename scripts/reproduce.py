"""End-to-end reproduce script (invoked by Makefile)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from safegrid.config.logging_config import get_logger, log_step, setup_logging

logger = get_logger("scripts.reproduce")


def main() -> int:
    seed = int(os.environ.get("SEED", "0"))
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault("WANDB_MODE", "disabled")
    setup_logging(run_name=f"phase0_sample_1mo_reproduce_seed{seed}")

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from scripts.build_data import main_with_cfg as build_with_cfg
    from scripts.run_experiment import run_experiment

    logger.info("Reproduce pipeline started (SEED=%s)", seed)

    GlobalHydra.instance().clear()
    data_cfg_dir = str(root / "configs" / "data")
    with initialize_config_dir(config_dir=data_cfg_dir, version_base=None):
        data_cfg = compose(config_name="sample_1mo", overrides=[f"seed={seed}"])
    with log_step(logger, "build_data"):
        build_with_cfg(data_cfg)

    GlobalHydra.instance().clear()
    exp_cfg_dir = str(root / "configs" / "experiments")
    with initialize_config_dir(config_dir=exp_cfg_dir, version_base=None):
        exp_cfg = compose(
            config_name="phase0_sample_1mo_reproduce",
            overrides=[
                f"data.seed={seed}",
                f"experiment.seed={seed}",
                "tracking.enabled=false",
            ],
        )
    with log_step(logger, "run_experiment"):
        run_experiment(exp_cfg)

    logger.info("Reproduce complete (SEED=%s)", seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
