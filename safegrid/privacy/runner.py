"""Phase 4 DP-FedAvg experiments and epsilon sweep."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf, open_dict

from safegrid.config.logging_config import get_logger
from safegrid.config.run_manifest import ManifestRecorder, RunManifest
from safegrid.federated.loop import run_fl_inprocess
from safegrid.federated.metrics_fl import evaluate_clients, non_iid_demand_stats
from safegrid.federated.partitions import build_all_clients, list_bas
from safegrid.federated.runner import (
    _load_featured_dataframe,
    _models_from_global_params,
)
from safegrid.models.fed_residual_mlp import FedResidualMLP, parameter_bytes
from safegrid.privacy.dp_fedavg import DPFedAvgConfig
from safegrid.privacy.dp_sgd import DPSGDConfig, train_centralized_dp_mlp
from safegrid.privacy.mia import pooled_mia
from safegrid.training.seeds import set_seed

logger = get_logger("privacy.runner")


def build_dp_config(cfg: DictConfig) -> DPFedAvgConfig:
    """Build DP-FedAvg config from Hydra ``privacy`` group."""
    if not cfg.get("privacy"):
        return DPFedAvgConfig(enabled=False)
    p = cfg.privacy
    if not bool(p.get("enabled", False)):
        return DPFedAvgConfig(enabled=False, seed=int(cfg.experiment.seed))

    target_eps = p.get("target_epsilon")
    if target_eps is not None:
        target_eps = float(target_eps)

    nm = p.get("noise_multiplier")
    noise_multiplier = float(nm) if nm is not None else 0.0

    return DPFedAvgConfig(
        enabled=True,
        clip_norm=float(p.get("clip_norm", 1.0)),
        noise_multiplier=noise_multiplier,
        target_epsilon=target_eps,
        target_delta=float(p.get("target_delta", 1e-5)),
        seed=int(cfg.experiment.seed),
    )


def run_dp_fl_experiment(
    cfg: DictConfig,
    root: Path | None = None,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """DP-FedAvg FL run with test metrics, privacy accounting, optional MIA and DP-SGD."""
    root = root or Path(__file__).resolve().parents[2]
    out_dir = root / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = RunManifest(
        experiment_name=str(cfg.experiment.name),
        model="fed_residual_mlp_dp",
        config_name=str(cfg.experiment.name),
        output_dir=str(out_dir),
    )

    def _run_body() -> tuple[dict[str, Any], dict[str, float]]:
        df_work = _load_featured_dataframe(cfg, root) if df is None else df
        set_seed(int(cfg.experiment.seed))
        bas = list_bas(df_work, list(cfg.fl.get("bas")) if cfg.fl.get("bas") else None)
        if cfg.fl.get("max_clients"):
            bas = bas[: int(cfg.fl.max_clients)]
        clients = build_all_clients(
                df_work,
                bas=bas,
                feature_cols=list(cfg.model.feature_cols)
                if cfg.model.get("feature_cols")
                else None,
                include_nowcast=bool(cfg.model.get("include_nowcast", False)),
                train_end=str(cfg.splits.train_end),
                val_end=str(cfg.splits.val_end),
                max_train_rows=int(cfg.fl.max_train_rows)
                if cfg.fl.get("max_train_rows")
                else None,
                max_eval_rows=int(cfg.fl.max_eval_rows) if cfg.fl.get("max_eval_rows") else None,
                seed=int(cfg.experiment.seed),
        )
        hidden = tuple(int(h) for h in cfg.model.hidden)
        device = str(cfg.model.get("device", "cpu"))
        dp = build_dp_config(cfg)

        fit_config = {
            "local_epochs": int(cfg.fl.local_epochs),
            "batch_size": int(cfg.fl.batch_size),
            "lr": float(cfg.fl.lr),
            "proximal_mu": 0.0,
        }

        global_params, fl_meta, local_by_ba = run_fl_inprocess(
            clients,
            strategy=str(cfg.fl.strategy),
            num_rounds=int(cfg.fl.num_rounds),
            hidden=hidden,
            device=device,
            fit_config=fit_config,
            fraction_fit=float(cfg.fl.fraction_fit),
            seed=int(cfg.experiment.seed),
            dp_config=dp,
        )
        models = _models_from_global_params(
            clients, global_params, hidden=hidden, device=device, local_params_by_ba=local_by_ba
        )
        test_eval = evaluate_clients(clients, models, split="test")

        payload: dict[str, Any] = {
            "config": OmegaConf.to_container(cfg, resolve=True),
            "n_clients": len(clients),
            "client_bas": sorted(clients.keys()),
            "feature_cols": next(iter(clients.values())).feature_cols,
            "parameter_bytes": parameter_bytes(
                FedResidualMLP(len(next(iter(clients.values())).feature_cols), hidden=hidden)
                .get_parameters()
            ),
            "results": {
                "federated": {**fl_meta, "test": test_eval},
            },
        }

        non_iid = non_iid_demand_stats(df_work, sorted(clients.keys()))
        (out_dir / "non_iid_train_demand.json").write_text(
            non_iid.to_json(orient="records", indent=2), encoding="utf-8"
        )
        payload["non_iid"] = non_iid.to_dict(orient="records")

        if bool(cfg.privacy.get("run_mia", True)):
            logger.info("Loss-based MIA (train=member, val=non-member)")
            payload["mia"] = pooled_mia(
                clients,
                models,
                max_samples_per_ba=int(cfg.privacy.get("mia_max_samples_per_ba", 500)),
                seed=int(cfg.experiment.seed),
            )

        if bool(cfg.privacy.get("run_dp_sgd", False)):
            logger.info("Centralized DP-SGD (Opacus) baseline")
            x = np.concatenate([c.x_train for c in clients.values()])
            y = np.concatenate([c.y_train for c in clients.values()])
            base = np.concatenate([c.base_train for c in clients.values()])
            xt = np.concatenate([c.x_test for c in clients.values()])
            yt = np.concatenate([c.y_test for c in clients.values()])
            bt = np.concatenate([c.base_test for c in clients.values()])
            n_feat = len(next(iter(clients.values())).feature_cols)
            dp_sgd = DPSGDConfig(
                target_epsilon=float(cfg.privacy.get("dp_sgd_epsilon", 1.0)),
                target_delta=float(cfg.privacy.get("target_delta", 1e-5)),
                max_grad_norm=float(cfg.privacy.get("clip_norm", 1.0)),
                epochs=int(cfg.fl.local_epochs),
                batch_size=int(cfg.fl.batch_size),
                lr=float(cfg.fl.lr),
                seed=int(cfg.experiment.seed),
            )
            payload["dp_sgd_centralized"] = train_centralized_dp_mlp(
                x,
                y,
                base,
                xt,
                yt,
                bt,
                n_features=n_feat,
                hidden=hidden,
                device=device,
                dp=dp_sgd,
            )

        return payload, test_eval.get("pooled", {})

    use_manifest = bool(cfg.get("logging", {}).get("to_file", True))
    if use_manifest:
        with ManifestRecorder(manifest, out_dir) as mf:
            payload, pooled = _run_body()
            mf.metrics = pooled
            out_file = out_dir / "dp_metrics.json"
            out_file.write_text(json.dumps(payload, indent=2, default=str))
            logger.info("Wrote %s", out_file)
            return payload

    payload, _ = _run_body()
    out_file = out_dir / "dp_metrics.json"
    out_file.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("Wrote %s", out_file)
    return payload


def run_dp_epsilon_sweep(
    cfg: DictConfig,
    root: Path | None = None,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Sweep target_epsilon values; write privacy–utility frontier."""
    root = root or Path(__file__).resolve().parents[2]
    out_dir = root / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    epsilons = list(cfg.privacy.epsilon_sweep)
    frontier: list[dict[str, Any]] = []
    if df is None:
        logger.info("Loading featured data once for epsilon sweep")
        df = _load_featured_dataframe(cfg, root)
    else:
        logger.info("Using preloaded featured data (%s rows)", len(df))

    for raw_eps in epsilons:
        run_cfg = cfg.copy()
        with open_dict(run_cfg):
            if raw_eps is None or (
                isinstance(raw_eps, str) and raw_eps.lower() in ("none", "inf")
            ):
                run_cfg.privacy.enabled = False
                run_cfg.privacy.target_epsilon = None
                run_cfg.privacy.noise_multiplier = 0.0
                label = "no_dp"
                eps_val = None
            else:
                eps_val = float(raw_eps)
                run_cfg.privacy.enabled = True
                run_cfg.privacy.target_epsilon = eps_val
                run_cfg.privacy.noise_multiplier = 0.0
                label = f"eps_{eps_val}".replace(".", "p")

            run_cfg.experiment.name = f"{cfg.experiment.name}_{label}"
            run_cfg.output_dir = str(out_dir / label)

        logger.info("DP sweep: %s target_epsilon=%s", label, eps_val)
        result = run_dp_fl_experiment(run_cfg, root=root, df=df)
        fed = result.get("results", {}).get("federated", {})
        pooled = fed.get("test", {}).get("pooled", {})
        priv = fed.get("privacy", {})
        frontier.append(
            {
                "label": label,
                "target_epsilon": eps_val,
                "realized_epsilon": priv.get("realized_epsilon"),
                "noise_multiplier": priv.get("noise_multiplier"),
                "pooled_mae": pooled.get("mae"),
                "pooled_rmse": pooled.get("rmse"),
                "pooled_r2": pooled.get("r2"),
                "mia_pooled_auc": result.get("mia", {}).get("pooled_auc"),
            }
        )

    summary = {"frontier": frontier, "config": OmegaConf.to_container(cfg, resolve=True)}
    out_path = out_dir / "dp_epsilon_frontier.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    logger.info("Wrote %s (%s points)", out_path, len(frontier))
    return summary
