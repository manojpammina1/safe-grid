"""Run the six-arm, one-seed T0 gate on the 2024 validation cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from omegaconf import OmegaConf

from safegrid.evaluation.metrics import normalized_mae
from safegrid.federated.validation import (
    fit_validation_neural_arm,
    load_validation_cohort,
    validation_nmae,
)
from safegrid.models.lightgbm_model import LightGBMQuantileForecaster

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/eia930_v5_gate.yaml"
DEFAULT_OUTPUT = ROOT / "outputs/publication/eia930-v5-validation-gate.json"


def run_gate(out: Path) -> dict:
    import torch

    if out.exists():
        raise FileExistsError(f"Choose an unused gate output path instead of {out}")
    torch.set_num_threads(1)
    config, data, clients, budget = load_validation_cohort(ROOT, CONFIG)
    seed = int(config.seed)
    features = next(iter(clients.values())).feature_cols
    scores = {
        "seasonal_naive": {
            ba: normalized_mae(arrays.y_val, arrays.base_val) for ba, arrays in clients.items()
        }
    }
    budgets = {"seasonal_naive": {"gradient_steps": 0}}
    print("Scored seasonal naive on 2024 validation", flush=True)

    scores["lightgbm"] = {}
    trees = {}
    print("Fitting local LightGBM", flush=True)
    for ba, rows in data.groupby("ba_id"):
        train = rows.loc[rows["split"] == "train"]
        val = rows.loc[rows["split"] == "val"]
        model = LightGBMQuantileForecaster(
            quantiles=[0.5], feature_cols=features, random_state=seed
        )
        model.fit(train[features], train["demand"])
        scores["lightgbm"][ba] = normalized_mae(val["demand"], model.predict(val[features]))
        trees[ba] = model._models[0.5].booster_.num_trees()
    budgets["lightgbm"] = {
        "gradient_steps": None, "trees_fit": trees, "total_trees_fit": sum(trees.values())
    }

    for arm in ("local", "centralized", "fedavg", "ditto"):
        started = perf_counter()
        print(f"Fitting {arm}", flush=True)
        models, budgets[arm] = fit_validation_neural_arm(arm, clients, budget, seed=seed)
        scores[arm] = validation_nmae(models, clients)
        budgets[arm]["wall_seconds"] = round(perf_counter() - started, 2)
        print(f"{arm} finished in {budgets[arm]['wall_seconds']} s", flush=True)

    medians = {arm: median(per_ba.values()) for arm, per_ba in scores.items()}
    harms = {
        arm: sum(score > scores["lightgbm"][ba] for ba, score in per_ba.items()) / len(clients)
        for arm, per_ba in scores.items()
    }
    best_local = min(medians["local"], medians["lightgbm"])
    threshold = best_local * (1 + float(config.gate_margin))
    data_config = OmegaConf.load(ROOT / str(config.data_config))
    with (ROOT / str(data_config.output_path)).open("rb") as handle:
        data_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {
        "tier": "T0",
        "seed": seed,
        "evaluation_split": "val",
        "validation_dates": list(data_config.splits.val),
        "development_sha256": data_hash,
        "gate_config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "feature_cols": features,
        "train_rows_by_ba": {ba: c.n_train for ba, c in clients.items()},
        "validation_rows_by_ba": {ba: len(c.y_val) for ba, c in clients.items()},
        "per_ba_nmae": scores,
        "median_nmae": medians,
        "harm_share_vs_lightgbm": harms,
        "budget": budgets,
        "federated_margin_threshold": threshold,
        "passing_federated_arms": [arm for arm in ("fedavg", "ditto") if medians[arm] <= threshold],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run_gate(args.out)
    print(json.dumps(report["median_nmae"], indent=2))
    print(args.out)


if __name__ == "__main__":
    main()
