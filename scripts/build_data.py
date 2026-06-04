"""Build dataset parquet from Hydra config."""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf


def run_build(cfg: DictConfig) -> Path:
    from safegrid.data.builder import build_sample_dataset

    root = Path(__file__).resolve().parents[1]
    out = root / cfg.output_path
    df = build_sample_dataset(out, n_days=int(cfg.n_days), seed=int(cfg.seed))
    print(f"Wrote {len(df):,} rows to {out}")
    return out


@hydra.main(version_base=None, config_path="../configs/data", config_name="sample_1mo")
def main(cfg: DictConfig) -> None:
    run_build(cfg)
    print(OmegaConf.to_yaml(cfg))


def main_with_cfg(cfg: DictConfig) -> Path:
    """Programmatic entry (Makefile / reproduce script)."""
    return run_build(cfg)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        raise SystemExit("Usage: python scripts/build_data.py [--config overrides]")
