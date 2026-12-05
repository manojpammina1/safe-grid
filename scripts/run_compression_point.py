"""Run one compression sweep point (load parquet before torch)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _preload_featured_parquet(root: Path, rel_path: str):
    import pyarrow.parquet as pq

    path = root / rel_path
    if "sample_1mo" in path.name.replace("\\", "/"):
        from safegrid.data.builder import build_sample_dataset
        from safegrid.federated.partitions import ensure_demand_forecast

        return ensure_demand_forecast(build_sample_dataset(n_days=31, seed=0))
    return pq.read_table(path).to_pandas()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="eia930_fl_compression_sweep")
    parser.add_argument("--method", required=True, help="e.g. none, magnitude:0.1")
    parser.add_argument("--out-root", default="outputs/eia930_fl_compression_sweep")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    df = _preload_featured_parquet(root, "data/processed/eia930_featured.parquet")

    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    from safegrid.federated.compression import parse_method_spec
    from safegrid.federated.compression_runner import run_compression_fl_experiment

    config_dir = str(root / "configs" / "experiments")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=args.config)

    comp = parse_method_spec(args.method)
    label = args.method.replace(":", "_").replace(".", "p")

    with open_dict(cfg):
        cfg.output_dir = str(root / args.out_root / label)
        cfg.experiment.name = f"{cfg.experiment.name}_{label}"
        cfg.compression.run_sweep = False
        cfg.logging.to_file = False

    result = run_compression_fl_experiment(cfg, root=root, df=df, compression=comp)
    fed = result["results"]["federated"]
    comm = fed.get("communication", {})
    summary = {
        "label": label,
        "method": comp.method,
        "spec": args.method,
        "pooled_mae": fed["test"]["pooled"]["mae"],
        "bytes_up_per_round": comm.get("bytes_up_per_round"),
        "comm_savings_pct": comm.get("comm_savings_pct", 0.0),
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
