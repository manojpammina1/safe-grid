"""Merge per-seed metrics JSON files into one multiseed summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safegrid.evaluation.multiseed import aggregate_metrics
from safegrid.training.trainer import TrainResult


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge seed metrics into multiseed JSON")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="metrics_seedN.json paths or directories containing them",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output metrics_multiseed.json path",
    )
    args = parser.parse_args()

    paths: list[Path] = []
    for raw in args.inputs:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("metrics_seed*.json")))
        else:
            paths.append(p)

    per_seed: list[TrainResult] = []
    seeds: list[int] = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        seed = int(data.get("seed", path.stem.replace("metrics_seed", "")))
        seeds.append(seed)
        per_seed.append(
            TrainResult(
                metrics=data["metrics"],
                conformal_coverage=data.get("conformal_coverage"),
                seed=seed,
            )
        )

    payload = {
        "seeds": seeds,
        "summary": aggregate_metrics(per_seed),
        "per_seed": [
            {
                "seed": r.seed,
                "metrics": r.metrics,
                "conformal_coverage": r.conformal_coverage,
            }
            for r in per_seed
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out} ({len(seeds)} seeds, mae={payload['summary']['mae']['mean']:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
