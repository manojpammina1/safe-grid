"""End-to-end multi-seed smoke (Phase 0 Step 5)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault("WANDB_MODE", "disabled")

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from scripts.build_data import main_with_cfg as build_with_cfg
    from scripts.run_experiment import run_experiment

    GlobalHydra.instance().clear()
    data_cfg_dir = str(root / "configs" / "data")
    with initialize_config_dir(config_dir=data_cfg_dir, version_base=None):
        data_cfg = compose(config_name="sample_1mo")
    build_with_cfg(data_cfg)

    GlobalHydra.instance().clear()
    exp_cfg_dir = str(root / "configs" / "experiments")
    with initialize_config_dir(config_dir=exp_cfg_dir, version_base=None):
        exp_cfg = compose(
            config_name="multiseed_smoke",
            overrides=["tracking.enabled=false"],
        )
    run_experiment(exp_cfg)
    print("Multi-seed smoke complete (5 seeds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
