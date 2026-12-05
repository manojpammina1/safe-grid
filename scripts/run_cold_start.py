"""Cold-start validation with fixed adaptation budgets and reusable donor models."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from safegrid.config.forecast_task import load_feature_tier
from safegrid.data.holdout import read_development, require_holdout_authorization
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.evaluation.leakage import per_ba_metrics
from safegrid.federated.cold_start import cold_start_split, ditto_join, fine_tune, history_client
from safegrid.federated.factorial import make_predictions
from safegrid.federated.loop import run_fl_inprocess
from safegrid.federated.runner import run_centralized_mlp
from safegrid.models.fed_residual_mlp import FedResidualMLP, TrainConfig, parameter_bytes
from safegrid.models.lightgbm_model import LightGBMQuantileForecaster
from safegrid.training.resources import cpu_workers
from safegrid.training.seeds import set_seed
from scripts.run_leakage_audit import budget_from_config, read_cohort

ROOT = Path(__file__).resolve().parents[1]


def model_from_params(params, client, hidden):
    model = FedResidualMLP(len(client.feature_cols), hidden=hidden, device="cpu")
    model.set_parameters(params)
    return model


def donor_bank(clients, target, date, seed, arm, profile, cache):
    if target in clients:
        raise ValueError("The target appears in the donor cohort")
    config = {
        "arm": arm,
        "target": target,
        "date": date,
        "seed": seed,
        "hidden": profile["hidden"],
        "batch_size": profile["batch_size"],
        "lr": profile[f"{arm}_lr"],
        "budget": profile[f"{arm}_budget"],
        "epoch_chunk": profile["epochs_per_round"],
        "cohort_sha256": profile["cohort_sha256"],
        "training_source_sha256": profile["training_source_sha256"],
    }
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    path = cache / digest
    weights = path / "parameters.npz"
    metadata = path / "manifest.json"
    if weights.is_file() and metadata.is_file():
        with np.load(weights) as arrays:
            params = [
                arrays[key].copy() for key in sorted(arrays, key=lambda k: int(k.split("_")[1]))
            ]
        info = json.loads(metadata.read_text())
        return params, {**info, "cache_hit": True, "fit_seconds_this_run": 0.0}
    started = perf_counter()
    set_seed(seed)
    if arm == "pool":
        epochs = profile["pool_budget"]
        train = TrainConfig(epochs, profile["batch_size"], profile["pool_lr"], device="cpu")
        models = run_centralized_mlp(
            clients, hidden=tuple(profile["hidden"]), device="cpu", train_cfg=train, seed=seed
        )
        params = [p.copy() for p in next(iter(models.values())).get_parameters()]
        steps = ceil(sum(c.n_train for c in clients.values()) / train.batch_size) * epochs
    else:
        params, _, _ = run_fl_inprocess(
            clients,
            strategy="fedavg",
            num_rounds=profile["fed_budget"],
            hidden=tuple(profile["hidden"]),
            device="cpu",
            fit_config={
                "local_epochs": profile["epochs_per_round"],
                "batch_size": profile["batch_size"],
                "lr": profile["fed_lr"],
            },
            seed=seed,
        )
        steps = sum(ceil(c.n_train / profile["batch_size"]) for c in clients.values())
        steps *= profile["epochs_per_round"] * profile["fed_budget"]
    fit_seconds = perf_counter() - started
    model_bytes = parameter_bytes(params)
    raw_bytes = sum(
        c.x_train.nbytes + c.y_train.nbytes + c.base_train.nbytes for c in clients.values()
    )
    info = {
        "configuration": config,
        "donor_ids": sorted(clients),
        "gradient_steps": steps,
        "model_bytes": model_bytes,
        "donor_rows": sum(c.n_train for c in clients.values()),
        "centralized_raw_bytes": raw_bytes if arm == "pool" else 0,
        "pretraining_bytes": 2 * len(clients) * profile["fed_budget"] * model_bytes
        if arm == "fed"
        else 0,
        "cache_hit": False,
        "fit_seconds_this_run": fit_seconds,
    }
    path.mkdir(parents=True, exist_ok=True)
    np.savez(weights, *params)
    metadata.write_text(json.dumps(info, indent=2))
    return params, info


def record_prediction(out, rows, prediction, split, arm, variant, seconds, communication):
    result = make_predictions(rows, prediction)
    metrics = per_ba_metrics(
        result,
        {split.target: split.history_mean},
        BA_REPORTING_TIMEZONE,
        {split.target: float((split.train.demand - split.train.demand_lag_168).abs().mean())},
    )[split.target]
    destination = out / arm / variant
    destination.mkdir(parents=True, exist_ok=True)
    result.to_parquet(destination / "predictions.parquet", index=False)
    return {
        "ba_id": split.target,
        "k": split.history_days,
        "arm": arm,
        "variant": variant,
        **metrics,
        "seconds": seconds,
        **communication,
        "expected_history_hours": split.expected_history_hours,
        "available_history_hours": split.available_history_hours,
        "missing_history_hours": split.missing_history_hours,
        "fitted_target_rows": len(split.train),
        "normalization": split.history_mean,
    }


def adaptation_candidates(config, selected, arm, sweep, gate):
    if gate:
        if arm == "local_lgbm":
            return [{"leaves": 63, "min_child": 20}]
        return [{"epochs": 3, "lr": 0.001, **({"strength": 0.1} if arm == "fed_prox_ft" else {})}]
    if not sweep:
        return [selected.get(arm, {})]
    if arm == "local_lgbm":
        return [
            {"leaves": n, "min_child": m}
            for n in config.local_lgbm_leaves
            for m in config.local_lgbm_min_child
        ]
    if arm == "local_mlp":
        return [{"epochs": e} for e in config.local_mlp_epochs]
    strengths = config.proximal_strengths if arm == "fed_prox_ft" else [None]
    return [
        {"epochs": e, "lr": lr, **({"strength": strength} if strength is not None else {})}
        for e in config.fine_tune_epochs
        for lr in config.fine_tune_lr
        for strength in strengths
    ]


def variant_name(settings):
    return (
        "fixed"
        if not settings
        else "_".join(f"{key}{value}" for key, value in sorted(settings.items()))
    )


def pretrain_fold(job):
    """Fill the donor cache while target-adaptation selection is still running."""
    import torch

    torch.set_num_threads(1)
    target, date, seed, histories, cell, cohort, output, _, _, profile = job
    tier = load_feature_tier(cell)
    frame = read_cohort(Path(cohort), tier)
    split = cold_start_split(frame, target, histories[0], date, tier)
    donors = {ba: history_client(data, tier) for ba, data in split.donors.groupby("ba_id")}
    meta = {}
    for arm in ("pool", "fed"):
        _, meta[arm] = donor_bank(donors, target, date, seed, arm, profile, Path(output) / "cache")
    return {
        "target": target,
        "date": date,
        "seed": seed,
        "pretrain_only": True,
        "cache_hits": {arm: row["cache_hit"] for arm, row in meta.items()},
        "fit_seconds": sum(row["fit_seconds_this_run"] for row in meta.values()),
    }


def run_fold(job):
    import torch

    torch.set_num_threads(1)
    target, date, seed, histories, cell, cohort, output, sweep, gate, profile = job
    cfg = OmegaConf.load(ROOT / "configs/cold_start.yaml")
    tier = load_feature_tier(cell)
    frame = read_cohort(Path(cohort), tier)
    history_observations = read_development(
        ROOT / "data/processed/eia930_v5_t0_development.parquet",
        ["timestamp", "ba_id", "demand"],
    )
    out = Path(output) / "val" / target / date / f"seed{seed}"
    summary = out / ("sweep.json" if sweep else "gate.json" if gate else "metrics.json")
    if summary.is_file():
        return {"target": target, "date": date, "seed": seed, "cached": True}
    selected_path = Path(output) / "val/selected_settings.json"
    selected = json.loads(selected_path.read_text())["settings"] if selected_path.is_file() else {}
    if not sweep and not gate and not selected:
        raise ValueError("Select the adaptation settings on validation first")
    first = cold_start_split(
        frame,
        target,
        histories[0],
        date,
        tier,
        window_days=int(cfg.window_days),
        history_observations=history_observations,
    )
    donors = {ba: history_client(data, tier) for ba, data in first.donors.groupby("ba_id")}
    cache = Path(output) / "cache"
    bank = {}
    bank_meta = {}
    for arm in ("pool", "fed"):
        bank[arm], bank_meta[arm] = donor_bank(donors, target, date, seed, arm, profile, cache)
    all_metrics = []
    for history in histories:
        split = cold_start_split(
            frame,
            target,
            history,
            date,
            tier,
            window_days=int(cfg.window_days),
            history_observations=history_observations,
        )
        client = history_client(split.train, tier, evaluation=split.evaluation)
        directory = out / f"k{history}"
        arms = (
            ["local_lgbm", "pool_ft", "fed_ft", "fed_prox_ft"]
            if gate
            else [
                "local_lgbm",
                "local_mlp",
                "pool_zs",
                "pool_ft",
                "fed_zs",
                "fed_ft",
                "fed_prox_ft",
                "ditto_join",
                "seasonal_naive",
                "eia_df",
            ]
        )
        fitted = {}
        for arm in arms:
            if arm in {"pool_zs", "fed_zs", "ditto_join", "seasonal_naive", "eia_df"}:
                candidates = [{}]
            else:
                candidates = adaptation_candidates(cfg, selected, arm, sweep, gate)
            for settings in candidates:
                variant = variant_name(settings)
                metric_file = directory / arm / variant / "metrics.json"
                prediction_file = metric_file.with_name("predictions.parquet")
                if metric_file.is_file() and prediction_file.is_file():
                    row = json.loads(metric_file.read_text())
                    all_metrics.append(row)
                    if arm in {"local_lgbm", "fed_ft"} and not sweep:
                        fitted[arm] = pd.read_parquet(
                            prediction_file, columns=["yhat"]
                        ).yhat.to_numpy()
                    continue
                started = perf_counter()
                comm = {"pretraining_bytes": 0, "onboarding_bytes": 0, "centralized_raw_bytes": 0}
                if arm == "local_lgbm":
                    model = LightGBMQuantileForecaster(
                        quantiles=[0.5],
                        feature_cols=tier.resolve(split.train.columns),
                        num_leaves=settings["leaves"],
                        min_child_samples=settings["min_child"],
                        random_state=seed,
                        n_jobs=1,
                    )
                    model.fit(split.train[client.feature_cols], split.train["demand"])
                    predicted = model.predict(split.evaluation[client.feature_cols])
                elif arm == "seasonal_naive":
                    predicted = client.base_val
                elif arm == "eia_df":
                    predicted = split.evaluation["demand_forecast"].to_numpy()
                elif arm == "ditto_join":
                    model, _ = ditto_join(
                        bank["fed"],
                        donors,
                        client,
                        hidden=tuple(profile["hidden"]),
                        rounds=int(cfg.ditto_join_rounds),
                        epochs=profile["epochs_per_round"] - 1,
                        personal_epochs=1,
                        lr=profile["fed_lr"],
                        strength=profile["ditto_lambda"],
                        batch_size=profile["batch_size"],
                        seed=seed,
                    )
                    predicted = model.predict_arrays(
                        client.x_val, client.base_val, scaler=client.scaler
                    )
                    comm["pretraining_bytes"] = bank_meta["fed"]["pretraining_bytes"]
                    comm["onboarding_bytes"] = (
                        int(cfg.ditto_join_rounds) * 2 * parameter_bytes(bank["fed"])
                    )
                    comm["continuing_donor_bytes"] = comm["onboarding_bytes"] * len(donors)
                else:
                    family = "pool" if arm.startswith("pool") else "fed"
                    if arm == "local_mlp":
                        set_seed(seed)
                        init = FedResidualMLP(
                            len(client.feature_cols), hidden=tuple(profile["hidden"]), device="cpu"
                        )
                        parameters = [p.copy() for p in init.get_parameters()]
                        lr = profile["local_lr"]
                    else:
                        parameters = bank[family]
                        lr = settings.get("lr", profile[f"{family}_lr"])
                        comm.update(
                            {
                                key: bank_meta[family][key]
                                for key in ("pretraining_bytes", "centralized_raw_bytes")
                            }
                        )
                        comm["onboarding_bytes"] = parameter_bytes(parameters)
                    if arm.endswith("_zs"):
                        model = model_from_params(parameters, client, tuple(profile["hidden"]))
                    else:
                        model = fine_tune(
                            parameters,
                            client,
                            hidden=tuple(profile["hidden"]),
                            epochs=settings["epochs"],
                            lr=lr,
                            batch_size=profile["batch_size"],
                            proximal_mu=settings.get("strength", 0.0),
                            seed=seed,
                        )
                    predicted = model.predict_arrays(
                        client.x_val, client.base_val, scaler=client.scaler
                    )
                seconds = perf_counter() - started
                row = record_prediction(
                    directory, split.evaluation, predicted, split, arm, variant, seconds, comm
                )
                row.update({"onboarding": date, "seed": seed, "settings": settings})
                metric_file.write_text(json.dumps(row, indent=2))
                all_metrics.append(row)
                if arm in {"local_lgbm", "fed_ft"} and not sweep:
                    fitted[arm] = predicted
        if not gate and not sweep:
            combination_started = perf_counter()
            predicted = (fitted["local_lgbm"] + fitted["fed_ft"]) / 2
            combination_seconds = perf_counter() - combination_started
            row = record_prediction(
                directory,
                split.evaluation,
                predicted,
                split,
                "avg_local_fed",
                "fixed",
                combination_seconds,
                {
                    "pretraining_bytes": bank_meta["fed"]["pretraining_bytes"],
                    "onboarding_bytes": parameter_bytes(bank["fed"]),
                    "centralized_raw_bytes": 0,
                },
            )
            row.update({"onboarding": date, "seed": seed, "settings": {}})
            all_metrics.append(row)
    out.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps({"metrics": all_metrics, "donors": bank_meta}, indent=2))
    return {
        "target": target,
        "date": date,
        "seed": seed,
        "histories": histories,
        "rows": len(all_metrics),
    }


def run(args):
    split = {"val": "val", "h1": "H1", "h2": "H2"}[args.split]
    require_holdout_authorization(
        split, prereg=args.prereg, freeze=args.freeze, h1_receipt=args.h1_receipt
    )
    if split != "val":
        raise PermissionError("An approved scoring run must be configured separately")
    if args.seed_start < 0 or args.seeds < 1 or args.seed_start + args.seeds > 3:
        raise ValueError("Cold-start validation uses only seeds 0, 1, and 2")
    if (args.sweep or args.gate) and args.seed_start != 0:
        raise ValueError("Selection and the gate must use seed 0")
    cfg = OmegaConf.load(ROOT / "configs/cold_start.yaml")
    cell = args.cell or str(cfg.primary_cell)
    cohort = args.leakage / "cohort" / f"{cell}.parquet"
    with cohort.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    plan = budget_from_config()
    profile = {
        "hidden": list(plan.hidden),
        "batch_size": plan.batch_size,
        "epochs_per_round": plan.epochs_per_round,
        "local_lr": plan.lr,
        "pool_lr": plan.lr,
        "fed_lr": plan.lr,
        "pool_budget": plan.max_epochs,
        "fed_budget": plan.max_rounds,
        "ditto_lambda": plan.ditto_lambda,
        "cohort_sha256": digest,
        "training_source_sha256": hashlib.sha256(
            b"".join(
                path.read_bytes()
                for path in (
                    ROOT / "safegrid/federated/cold_start.py",
                    ROOT / "safegrid/federated/loop.py",
                    ROOT / "safegrid/models/fed_residual_mlp.py",
                )
            )
        ).hexdigest(),
    }
    if not args.gate:
        for arm, family in (
            ("centralized", "pool"),
            ("fedavg", "fed"),
            ("local", "local"),
            ("ditto", "ditto"),
        ):
            if args.pretrain_only and family in {"local", "ditto"}:
                continue
            source = args.leakage / cell / arm
            chosen = json.loads((source / "selected_settings.json").read_text())["selected"]
            stats = json.loads((source / "seed0/metrics_per_ba.json").read_text())["budget"]
            if family in {"pool", "fed"}:
                profile[f"{family}_lr"] = chosen["lr"]
                profile[f"{family}_budget"] = stats.get(
                    "selected_round", stats.get("selected_epochs")
                )
            elif family == "local":
                profile["local_lr"] = chosen["lr"]
            else:
                profile["ditto_lambda"] = chosen["ditto_lambda"]
    dates = ["2024-04-01"] if args.gate else list(cfg.onboarding_dates)
    histories = [30] if args.gate else list(cfg.history_days)
    seeds = (
        [0]
        if args.sweep or args.gate
        else list(range(args.seed_start, args.seed_start + args.seeds))
    )
    metadata = pd.read_parquet(cohort, columns=["ba_id"])
    bas = sorted(metadata["ba_id"].unique())
    jobs = [
        (
            ba,
            date,
            seed,
            histories,
            cell,
            str(cohort),
            str(args.output),
            args.sweep,
            args.gate,
            profile,
        )
        for date in dates
        for seed in seeds
        for ba in bas
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.pretrain_only:
        profile_path = args.output / "pretrain_profile.json"
        saved_profile = {
            key: value for key, value in profile.items() if key not in {"local_lr", "ditto_lambda"}
        }
    else:
        profile_path = args.output / "profile.json"
        saved_profile = profile
    if profile_path.is_file() and json.loads(profile_path.read_text()) != saved_profile:
        raise FileExistsError(
            "This output already uses another donor profile; choose a fresh output"
        )
    profile_path.write_text(json.dumps(saved_profile, indent=2))
    operation = pretrain_fold if args.pretrain_only else run_fold
    if args.workers == 1:
        results = map(operation, jobs)
        for result in results:
            print(json.dumps(result), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(operation, job) for job in jobs]
            for completed, future in enumerate(as_completed(futures), start=1):
                print(
                    json.dumps({**future.result(), "completed": completed, "total": len(jobs)}),
                    flush=True,
                )


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--split", choices=["val", "h1", "h2"], default="val")
    result.add_argument("--seeds", type=int, default=3)
    result.add_argument("--seed-start", type=int, default=0)
    result.add_argument("--workers", type=int, default=cpu_workers())
    result.add_argument("--sweep", action="store_true")
    result.add_argument("--gate", action="store_true")
    result.add_argument("--pretrain-only", action="store_true")
    result.add_argument("--cell")
    result.add_argument("--leakage", type=Path, default=ROOT / "outputs/leakage")
    result.add_argument("--output", type=Path, default=ROOT / "outputs/cold_start")
    result.add_argument("--prereg", type=Path)
    result.add_argument("--freeze", type=Path)
    result.add_argument("--h1-receipt", type=Path)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
