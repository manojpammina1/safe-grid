"""Select each neural arm independently on median per-BA validation nMAE."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from statistics import median

from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from safegrid.federated.metrics_fl import evaluate_clients
from safegrid.federated.runner import (
    _prepare_fl_data,
    run_centralized_mlp,
    run_fl_simulation,
    run_local_baselines,
)
from safegrid.models.fed_residual_mlp import TrainConfig

ROOT = Path(__file__).resolve().parents[1]

CANDIDATES = [
    {"lr": 0.001, "local_epochs": 2, "num_rounds": 10, "label": "baseline"},
    {"lr": 0.01, "local_epochs": 3, "num_rounds": 10, "label": "lr1e-2_e3_r10"},
    {"lr": 0.003, "local_epochs": 5, "num_rounds": 10, "label": "lr3e-3_e5_r10"},
    {"lr": 0.01, "local_epochs": 5, "num_rounds": 15, "label": "lr1e-2_e5_r15"},
    {"lr": 0.005, "local_epochs": 4, "num_rounds": 12, "label": "lr5e-3_e4_r12"},
]
DITTO_LAMBDAS = (0.01, 0.1, 1.0)


def _scored(candidate: dict, metrics: dict) -> dict:
    scores = [values["nmae"] for values in metrics["per_ba"].values()]
    if not scores or not all(isfinite(value) for value in scores):
        raise ValueError("Candidate requires a finite validation nMAE for every BA")
    return {**candidate, "median_validation_nmae": median(scores)}


def main() -> int:
    config_dir = str(ROOT / "configs" / "experiments")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="eia930_fl_mlp_fedavg")

    _, clients, _ = _prepare_fl_data(cfg, ROOT, include_test=False)
    hidden = tuple(int(h) for h in cfg.model.hidden)
    device = str(cfg.model.device)
    seed = int(cfg.experiment.seed)

    results: dict[str, list[dict]] = {
        arm: [] for arm in ("local", "centralized", "fedavg", "ditto")
    }
    for cand in CANDIDATES:
        train_cfg = TrainConfig(
            local_epochs=int(cand["local_epochs"]),
            batch_size=int(cfg.fl.batch_size),
            lr=float(cand["lr"]),
            device=device,
        )
        with open_dict(cfg):
            cfg.fl.lr = cand["lr"]
            cfg.fl.local_epochs = cand["local_epochs"]
            cfg.fl.num_rounds = cand["num_rounds"]

        local_models = run_local_baselines(
            clients, hidden=hidden, device=device, train_cfg=train_cfg, seed=seed
        )
        local_eval = evaluate_clients(clients, local_models, split="val")
        results["local"].append(_scored(cand, local_eval))
        cen_models = run_centralized_mlp(
            clients, hidden=hidden, device=device, train_cfg=train_cfg, seed=seed
        )
        cen_eval = evaluate_clients(clients, cen_models, split="val")
        results["centralized"].append(_scored(cand, cen_eval))

        cfg.fl.strategy = "fedavg"
        fed_eval = run_fl_simulation(cfg, clients, evaluation_split="val")["val"]
        results["fedavg"].append(_scored(cand, fed_eval))
        cfg.fl.strategy = "ditto"
        for strength in DITTO_LAMBDAS:
            with open_dict(cfg.fl):
                cfg.fl.ditto_lambda = strength
            ditto_eval = run_fl_simulation(cfg, clients, evaluation_split="val")["val"]
            results["ditto"].append(_scored({**cand, "ditto_lambda": strength}, ditto_eval))

    best = {
        arm: min(candidates, key=lambda row: row["median_validation_nmae"])
        for arm, candidates in results.items()
    }
    out = ROOT / "outputs" / "fl_hparam_tune" / "grid_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "split": "val",
                "objective": "median_validation_nmae",
                "candidates": results,
                "best": best,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nBEST:", json.dumps(best, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
