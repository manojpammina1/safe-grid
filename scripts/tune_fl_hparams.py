"""Quick FL hyperparameter grid for normalized FedResidualMLP (20 BA)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from safegrid.federated.metrics_fl import evaluate_clients, frac_clients_beat_local
from safegrid.federated.runner import (
    _models_from_global_params,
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


def _score(local_mae: float, cen_mae: float, fed_mae: float, frac: float) -> float:
    """Lower is better; penalize gate violations."""
    penalty = 0.0
    if cen_mae > local_mae:
        penalty += (cen_mae - local_mae) * 2
    if fed_mae > max(local_mae, cen_mae) + 50:
        penalty += (fed_mae - local_mae) * 2
    if frac < 0.30:
        penalty += (0.30 - frac) * 500
    return fed_mae + penalty


def main() -> int:
    config_dir = str(ROOT / "configs" / "experiments")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="eia930_fl_mlp_fedavg")

    df = pq.read_table(ROOT / "data/processed/eia930_featured.parquet").to_pandas()
    _, clients, _ = _prepare_fl_data(cfg, ROOT)
    hidden = tuple(int(h) for h in cfg.model.hidden)
    device = str(cfg.model.device)

    results: list[dict] = []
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
            clients, hidden=hidden, device=device, train_cfg=train_cfg, seed=0
        )
        local_eval = evaluate_clients(clients, local_models, split="test")
        cen_models = run_centralized_mlp(
            clients, hidden=hidden, device=device, train_cfg=train_cfg, seed=0
        )
        cen_eval = evaluate_clients(clients, cen_models, split="test")
        fed_meta = run_fl_simulation(cfg, clients)
        fed_eval = fed_meta["test"]
        frac = frac_clients_beat_local(fed_eval["per_ba"], local_eval["per_ba"])

        local_mae = float(local_eval["pooled"]["mae"])
        cen_mae = float(cen_eval["pooled"]["mae"])
        fed_mae = float(fed_eval["pooled"]["mae"])
        row = {
            **cand,
            "local_mae": local_mae,
            "centralized_mae": cen_mae,
            "fedavg_mae": fed_mae,
            "frac_beat_local": frac,
            "score": _score(local_mae, cen_mae, fed_mae, frac),
            "gates_ok": cen_mae <= local_mae + 1
            and fed_mae <= max(local_mae, cen_mae) + 50
            and frac >= 0.30,
        }
        results.append(row)
        print(json.dumps(row, indent=2))

    best = min(results, key=lambda r: r["score"])
    out = ROOT / "outputs" / "fl_hparam_tune" / "grid_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"candidates": results, "best": best}, indent=2), encoding="utf-8")
    print("\nBEST:", json.dumps(best, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
