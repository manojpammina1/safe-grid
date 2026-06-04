"""Run one DP sweep point (subprocess-friendly; load parquet before torch)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _preload_featured_parquet(root: Path, rel_path: str) -> "object":
    """Load featured parquet before any safegrid/torch import (Windows stability)."""
    import pyarrow.parquet as pq

    path = root / rel_path
    if "sample_1mo" in path.name.replace("\\", "/"):
        from safegrid.data.builder import build_sample_dataset
        from safegrid.federated.partitions import ensure_demand_forecast

        return ensure_demand_forecast(build_sample_dataset(n_days=31, seed=0))
    return pq.read_table(path).to_pandas()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="eia930_dp_fedavg_sweep")
    parser.add_argument("--label", required=True)
    parser.add_argument("--epsilon", default="none")
    parser.add_argument("--out-root", default="outputs/eia930_dp_fedavg_sweep")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_path = "data/processed/eia930_featured.parquet"
    df = _preload_featured_parquet(root, data_path)

    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    from safegrid.privacy.runner import run_dp_fl_experiment

    config_dir = str(root / "configs" / "experiments")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=args.config)

    eps_val = None
    if args.epsilon.lower() not in ("none", "inf", "null"):
        eps_val = float(args.epsilon)

    with open_dict(cfg):
        cfg.output_dir = str(root / args.out_root / args.label)
        cfg.experiment.name = f"{cfg.experiment.name}_{args.label}"
        if eps_val is None:
            cfg.privacy.enabled = False
            cfg.privacy.target_epsilon = None
            cfg.privacy.noise_multiplier = 0.0
        else:
            cfg.privacy.enabled = True
            cfg.privacy.target_epsilon = eps_val
            cfg.privacy.noise_multiplier = 0.0
        cfg.privacy.run_sweep = False
        cfg.logging.to_file = False

    result = run_dp_fl_experiment(cfg, root=root, df=df)
    summary = {
        "label": args.label,
        "target_epsilon": eps_val,
        "realized_epsilon": result["results"]["federated"]["privacy"]["realized_epsilon"],
        "noise_multiplier": result["results"]["federated"]["privacy"]["noise_multiplier"],
        "pooled_mae": result["results"]["federated"]["test"]["pooled"]["mae"],
        "mia_pooled_auc": result.get("mia", {}).get("pooled_auc"),
    }
    out_root = root / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    partial = out_root / "frontier_partial.jsonl"
    with partial.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
