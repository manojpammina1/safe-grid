"""Run Phase 3 FL, centralized MLP, and local-only MLP experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from safegrid.config.logging_config import get_logger
from safegrid.config.run_manifest import ManifestRecorder, RunManifest
from safegrid.federated.loop import run_fl_inprocess
from safegrid.federated.metrics_fl import (
    evaluate_clients,
    frac_clients_beat_local,
    non_iid_demand_stats,
)
from safegrid.federated.partitions import build_all_clients, list_bas
from safegrid.models.fed_residual_mlp import FedResidualMLP, TrainConfig, parameter_bytes
from safegrid.training.seeds import set_seed

logger = get_logger("federated.runner")


def _cfg_get(cfg: DictConfig, *keys: str, default: Any = None) -> Any:
    node = cfg
    for k in keys:
        if not hasattr(node, k):
            return default
        node = getattr(node, k)
    return node


def run_local_baselines(
    clients: dict,
    *,
    hidden: tuple[int, ...],
    device: str,
    train_cfg: TrainConfig,
    seed: int,
) -> dict[str, FedResidualMLP]:
    set_seed(seed)
    models: dict[str, FedResidualMLP] = {}
    for ba, arrays in clients.items():
        m = FedResidualMLP(len(arrays.feature_cols), hidden=hidden, device=device)
        m.fit_arrays(
            arrays.x_train,
            arrays.y_train,
            arrays.base_train,
            config=train_cfg,
            scaler=arrays.scaler,
        )
        models[ba] = m
    return models


def run_centralized_mlp(
    clients: dict,
    *,
    hidden: tuple[int, ...],
    device: str,
    train_cfg: TrainConfig,
    seed: int,
) -> dict[str, FedResidualMLP]:
    """Train one global MLP on per-BA-normalized pooled residuals; evaluate per BA."""
    import numpy as np

    set_seed(seed)
    x_norm = np.concatenate([c.scaler.norm_x(c.x_train) for c in clients.values()])
    r_norm = np.concatenate([c.scaler.norm_r(c.y_train, c.base_train) for c in clients.values()])
    n_feat = len(next(iter(clients.values())).feature_cols)
    model = FedResidualMLP(n_feat, hidden=hidden, device=device)
    model.fit_normalized_arrays(x_norm, r_norm, config=train_cfg)
    return {ba: model for ba in clients}


def _models_from_global_params(
    clients: dict,
    global_params: list,
    *,
    hidden: tuple[int, ...],
    device: str,
    local_params_by_ba: dict[str, list] | None = None,
) -> dict[str, FedResidualMLP]:
    models: dict[str, FedResidualMLP] = {}
    for ba, arrays in clients.items():
        m = FedResidualMLP(len(arrays.feature_cols), hidden=hidden, device=device)
        if local_params_by_ba and ba in local_params_by_ba:
            m.set_parameters(local_params_by_ba[ba])
        else:
            m.set_parameters(global_params)
        models[ba] = m
    return models


def run_fl_simulation(
    cfg: DictConfig,
    clients: dict,
    *,
    evaluation_split: Literal["val", "test"] = "test",
) -> dict[str, Any]:
    set_seed(int(_cfg_get(cfg, "experiment", "seed", default=0)))
    hidden = tuple(int(h) for h in _cfg_get(cfg, "model", "hidden", default=[64, 32]))
    device = str(_cfg_get(cfg, "model", "device", default="cpu"))
    strategy_name = str(_cfg_get(cfg, "fl", "strategy", default="fedavg"))
    num_rounds = int(_cfg_get(cfg, "fl", "num_rounds", default=2))
    seed = int(_cfg_get(cfg, "experiment", "seed", default=0))

    fit_config = {
        "local_epochs": int(_cfg_get(cfg, "fl", "local_epochs", default=1)),
        "batch_size": int(_cfg_get(cfg, "fl", "batch_size", default=256)),
        "lr": float(_cfg_get(cfg, "fl", "lr", default=1e-3)),
        "proximal_mu": float(_cfg_get(cfg, "fl", "proximal_mu", default=0.01))
        if strategy_name.lower() in ("fedprox", "ditto")
        else 0.0,
        "ditto_lambda": float(_cfg_get(cfg, "fl", "ditto_lambda", default=0.01)),
        "ditto_local_epochs": int(_cfg_get(cfg, "fl", "ditto_local_epochs", default=1)),
    }

    if strategy_name.lower() == "fedadam":
        logger.warning(
            "FedAdam server aggregation uses Flower Ray simulation; "
            "falling back to in-process FedAvg-weighted mean for stable eval."
        )
    dp_config = None
    if cfg.get("privacy") and bool(_cfg_get(cfg, "privacy", "enabled", default=False)):
        from safegrid.privacy.runner import build_dp_config

        dp_config = build_dp_config(cfg)

    compression_config = None
    if cfg.get("compression"):
        from safegrid.federated.compression import build_compression_config

        compression_config = build_compression_config(cfg)

    global_params, meta, local = run_fl_inprocess(
        clients,
        strategy=strategy_name,
        num_rounds=num_rounds,
        hidden=hidden,
        device=device,
        fit_config=fit_config,
        fraction_fit=float(_cfg_get(cfg, "fl", "fraction_fit", default=1.0)),
        seed=seed,
        dp_config=dp_config,
        compression_config=compression_config,
    )
    if strategy_name.lower() == "fedadam":
        meta["fedadam_note"] = "in_process_fedavg_aggregate"

    eval_models = _models_from_global_params(
        clients, global_params, hidden=hidden, device=device, local_params_by_ba=local
    )
    metrics = evaluate_clients(clients, eval_models, split=evaluation_split)
    return {**meta, evaluation_split: metrics}


def _load_featured_dataframe(
    cfg: DictConfig, root: Path, *, include_test: bool = True
) -> pd.DataFrame:
    """Load featured parquet; rebuild sample_1mo in-memory when needed.

    On Windows, call this before importing torch (see ``scripts/run_dp_sweep_point.py``).
    """
    path = root / cfg.data.output_path
    if "sample_1mo" in path.name.replace("\\", "/"):
        from safegrid.data.builder import build_sample_dataset
        from safegrid.federated.partitions import ensure_demand_forecast

        return ensure_demand_forecast(
            build_sample_dataset(n_days=31, seed=int(cfg.experiment.seed))
        )
    import pyarrow.parquet as pq

    filters = None
    if not include_test:
        timezone = pq.read_schema(path).field("timestamp").type.tz
        cutoff = pd.Timestamp(str(cfg.splits.val_end), tz=timezone)
        filters = [("timestamp", "<=", cutoff)]
    return pq.read_table(path, filters=filters).to_pandas()


def _prepare_fl_data(
    cfg: DictConfig, root: Path, *, include_test: bool = True
) -> tuple[pd.DataFrame, dict, list[str]]:
    df = _load_featured_dataframe(cfg, root, include_test=include_test)
    bas = list_bas(df, list(cfg.fl.get("bas")) if cfg.fl.get("bas") else None)
    if cfg.fl.get("max_clients"):
        bas = bas[: int(cfg.fl.max_clients)]
    clients = build_all_clients(
        df,
        bas=bas,
        feature_cols=list(cfg.model.feature_cols) if cfg.model.get("feature_cols") else None,
        include_nowcast=bool(cfg.model.get("include_nowcast", False)),
        train_end=str(cfg.splits.train_end),
        val_end=str(cfg.splits.val_end),
        max_train_rows=int(cfg.fl.max_train_rows) if cfg.fl.get("max_train_rows") else None,
        max_eval_rows=int(cfg.fl.max_eval_rows) if cfg.fl.get("max_eval_rows") else None,
        seed=int(cfg.experiment.seed),
        include_test=include_test,
    )
    return df, clients, bas


def _execute_fl_regimes(
    cfg: DictConfig,
    clients: dict,
    df: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Any]:
    hidden = tuple(int(h) for h in cfg.model.hidden)
    device = str(cfg.model.get("device", "cpu"))
    train_cfg = TrainConfig(
        local_epochs=int(cfg.fl.local_epochs),
        batch_size=int(cfg.fl.batch_size),
        lr=float(cfg.fl.lr),
        device=device,
    )
    seed = int(cfg.experiment.seed)

    payload: dict[str, Any] = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "n_clients": len(clients),
        "client_bas": sorted(clients.keys()),
        "feature_cols": next(iter(clients.values())).feature_cols,
        "parameter_bytes": parameter_bytes(
            FedResidualMLP(len(next(iter(clients.values())).feature_cols), hidden=hidden)
            .get_parameters()
        ),
    }

    non_iid = non_iid_demand_stats(df, sorted(clients.keys()))
    non_iid_path = out_dir / "non_iid_train_demand.json"
    non_iid_path.write_text(non_iid.to_json(orient="records", indent=2), encoding="utf-8")
    payload["non_iid"] = non_iid.to_dict(orient="records")

    regimes = list(cfg.fl.get("regimes") or ["federated"])
    results: dict[str, Any] = {}

    if "local" in regimes:
        logger.info("Training local-only MLP per BA (%s clients)", len(clients))
        local_models = run_local_baselines(
            clients, hidden=hidden, device=device, train_cfg=train_cfg, seed=seed
        )
        results["local"] = evaluate_clients(clients, local_models, split="test")

    if "centralized" in regimes:
        logger.info("Training centralized pooled MLP")
        cen_models = run_centralized_mlp(
            clients, hidden=hidden, device=device, train_cfg=train_cfg, seed=seed
        )
        results["centralized"] = evaluate_clients(clients, cen_models, split="test")

    if "federated" in regimes:
        logger.info(
            "FL simulation: strategy=%s rounds=%s clients=%s fraction_fit=%s",
            cfg.fl.strategy,
            cfg.fl.num_rounds,
            len(clients),
            cfg.fl.fraction_fit,
        )
        results["federated"] = run_fl_simulation(cfg, clients)

    if "federated" in results and "local" in results:
        results["fairness"] = {
            "frac_clients_beat_local": frac_clients_beat_local(
                results["federated"]["test"]["per_ba"],
                results["local"]["per_ba"],
            ),
        }

    payload["results"] = results
    return payload


def run_fl_experiment(cfg: DictConfig, root: Path | None = None) -> dict[str, Any]:
    root = root or Path(__file__).resolve().parents[2]
    out_dir = root / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = RunManifest(
        experiment_name=str(cfg.experiment.name),
        model="fed_residual_mlp",
        config_name=str(cfg.experiment.name),
        output_dir=str(out_dir),
    )

    with ManifestRecorder(manifest, out_dir) as mf:
        df, clients, _ = _prepare_fl_data(cfg, root)
        payload = _execute_fl_regimes(cfg, clients, df, out_dir)
        fed_test = payload.get("results", {}).get("federated", {}).get("test", {})
        mf.metrics = fed_test.get("pooled", {})
        out_file = out_dir / "fl_metrics.json"
        out_file.write_text(json.dumps(payload, indent=2, default=str))
        logger.info("Wrote %s", out_file)
        return payload


def run_fl_multiseed(cfg: DictConfig, root: Path | None = None) -> dict[str, Any]:
    """Run FL experiment across seeds; aggregate pooled metrics for one regime."""
    from safegrid.federated.multiseed import FLMultiSeedResult, aggregate_fl_multiseed

    root = root or Path(__file__).resolve().parents[2]
    out_dir = root / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in cfg.experiment.seeds]
    regimes = list(cfg.fl.get("regimes") or ["federated"])
    regime = str(cfg.fl.get("multiseed_regime") or regimes[0])

    df, clients_template, bas_list = _prepare_fl_data(cfg, root)
    feat_cols = clients_template[next(iter(clients_template))].feature_cols
    per_seed: list[dict[str, Any]] = []

    for seed in seeds:
        logger.info("FL multiseed: seed=%s regime=%s", seed, regime)
        cfg_seed = cfg.copy()
        cfg_seed.experiment.seed = seed
        clients = build_all_clients(
            df,
            bas=bas_list,
            feature_cols=feat_cols,
            include_nowcast=bool(cfg.model.get("include_nowcast", False)),
            train_end=str(cfg.splits.train_end),
            val_end=str(cfg.splits.val_end),
            max_train_rows=int(cfg.fl.max_train_rows) if cfg.fl.get("max_train_rows") else None,
            max_eval_rows=int(cfg.fl.max_eval_rows) if cfg.fl.get("max_eval_rows") else None,
            seed=seed,
        )
        payload = _execute_fl_regimes(cfg_seed, clients, df, out_dir)
        payload["seed"] = seed
        per_seed.append(payload)
        seed_file = out_dir / f"fl_metrics_seed{seed}.json"
        seed_file.write_text(json.dumps(payload, indent=2, default=str))

    summary = aggregate_fl_multiseed(per_seed, regime=regime)
    result = FLMultiSeedResult(seeds=seeds, per_seed=per_seed, summary=summary)
    out_payload = result.to_dict()
    out_payload["regime"] = regime
    out_payload["strategy"] = str(cfg.fl.get("strategy", "fedavg"))
    out_file = out_dir / "fl_metrics_multiseed.json"
    out_file.write_text(json.dumps(out_payload, indent=2, default=str))
    logger.info("Multi-seed summary (%s): %s", regime, summary)
    logger.info("Wrote %s", out_file)
    return out_payload
