"""Phase 5 FL experiments with communication compression sweeps."""

from __future__ import annotations


import json

from pathlib import Path

from typing import Any


import pandas as pd

from omegaconf import DictConfig, OmegaConf, open_dict


from safegrid.config.logging_config import get_logger

from safegrid.config.run_manifest import ManifestRecorder, RunManifest

from safegrid.federated.compression import (
    CompressionConfig,
    build_compression_config,
    parse_method_spec,
)

from safegrid.federated.loop import run_fl_inprocess

from safegrid.federated.metrics_fl import evaluate_clients, non_iid_demand_stats

from safegrid.federated.partitions import build_all_clients, list_bas

from safegrid.federated.runner import _load_featured_dataframe, _models_from_global_params

from safegrid.models.fed_residual_mlp import FedResidualMLP, parameter_bytes

from safegrid.training.seeds import set_seed


logger = get_logger("federated.compression_runner")


def run_compression_fl_experiment(
    cfg: DictConfig,
    root: Path | None = None,
    *,
    df: pd.DataFrame | None = None,
    compression: CompressionConfig | None = None,
) -> dict[str, Any]:
    """FedAvg FL with client-side compression; writes ``compression_metrics.json``."""

    root = root or Path(__file__).resolve().parents[2]

    out_dir = root / cfg.output_dir

    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = RunManifest(
        experiment_name=str(cfg.experiment.name),
        model="fed_residual_mlp_compression",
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
            feature_cols=list(cfg.model.feature_cols) if cfg.model.get("feature_cols") else None,
            include_nowcast=bool(cfg.model.get("include_nowcast", False)),
            train_end=str(cfg.splits.train_end),
            val_end=str(cfg.splits.val_end),
            max_train_rows=int(cfg.fl.max_train_rows) if cfg.fl.get("max_train_rows") else None,
            max_eval_rows=int(cfg.fl.max_eval_rows) if cfg.fl.get("max_eval_rows") else None,
            seed=int(cfg.experiment.seed),
        )

        comp_cfg = compression or build_compression_config(cfg)

        hidden = tuple(int(h) for h in cfg.model.hidden)

        device = str(cfg.model.get("device", "cpu"))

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
            compression_config=comp_cfg,
        )

        models = _models_from_global_params(
            clients, global_params, hidden=hidden, device=device, local_params_by_ba=local_by_ba
        )

        test_eval = evaluate_clients(clients, models, split="test")

        fl_meta["test"] = test_eval

        payload: dict[str, Any] = {
            "config": OmegaConf.to_container(cfg, resolve=True),
            "n_clients": len(clients),
            "client_bas": sorted(clients.keys()),
            "feature_cols": next(iter(clients.values())).feature_cols,
            "parameter_bytes": parameter_bytes(
                FedResidualMLP(
                    len(next(iter(clients.values())).feature_cols), hidden=hidden
                ).get_parameters()
            ),
            "results": {"federated": fl_meta},
        }

        non_iid = non_iid_demand_stats(df_work, sorted(clients.keys()))

        (out_dir / "non_iid_train_demand.json").write_text(
            non_iid.to_json(orient="records", indent=2), encoding="utf-8"
        )

        payload["non_iid"] = non_iid.to_dict(orient="records")

        return payload, test_eval.get("pooled", {})

    use_manifest = bool(cfg.get("logging", {}).get("to_file", True))

    if use_manifest:
        with ManifestRecorder(manifest, out_dir) as mf:
            payload, pooled = _run_body()

            mf.metrics = pooled

            out_file = out_dir / "compression_metrics.json"

            out_file.write_text(json.dumps(payload, indent=2, default=str))

            logger.info("Wrote %s", out_file)

            return payload

    payload, _ = _run_body()

    out_file = out_dir / "compression_metrics.json"

    out_file.write_text(json.dumps(payload, indent=2, default=str))

    logger.info("Wrote %s", out_file)

    return payload


def run_compression_method_sweep(
    cfg: DictConfig,
    root: Path | None = None,
    *,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Sweep compression methods; write communication–accuracy frontier."""

    root = root or Path(__file__).resolve().parents[2]

    out_dir = root / cfg.output_dir

    out_dir.mkdir(parents=True, exist_ok=True)

    methods = list(cfg.compression.methods_sweep)

    frontier: list[dict[str, Any]] = []

    if df is None:
        logger.info("Loading featured data for compression sweep")

        df = _load_featured_dataframe(cfg, root)

    else:
        logger.info("Using preloaded featured data (%s rows)", len(df))

    for spec in methods:
        comp = parse_method_spec(str(spec))

        label = str(spec).replace(":", "_").replace(".", "p")

        run_cfg = cfg.copy()

        with open_dict(run_cfg):
            run_cfg.experiment.name = f"{cfg.experiment.name}_{label}"

            run_cfg.output_dir = str(out_dir / label)

            run_cfg.compression.run_sweep = False

        logger.info("Compression sweep: %s (%s)", label, comp.method)

        result = run_compression_fl_experiment(run_cfg, root=root, df=df, compression=comp)

        fed = result.get("results", {}).get("federated", {})

        pooled = fed.get("test", {}).get("pooled", {})

        comm = fed.get("communication", {})

        frontier.append(
            {
                "label": label,
                "method": comp.method,
                "spec": str(spec),
                "pooled_mae": pooled.get("mae"),
                "pooled_rmse": pooled.get("rmse"),
                "pooled_r2": pooled.get("r2"),
                "bytes_up_per_round": comm.get("bytes_up_per_round"),
                "bytes_down_per_round": comm.get("bytes_down_per_round"),
                "comm_savings_pct": comm.get("comm_savings_pct", 0.0),
                "parameter_bytes": comm.get("parameter_bytes"),
            }
        )

    summary = {"frontier": frontier, "config": OmegaConf.to_container(cfg, resolve=True)}

    out_path = out_dir / "compression_frontier.json"

    out_path.write_text(json.dumps(summary, indent=2, default=str))

    logger.info("Wrote %s (%s points)", out_path, len(frontier))

    return summary
