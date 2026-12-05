"""Approved cold-start scoring using the unchanged frozen adaptation algorithm.

score_fold follows the validation run_fold; only the approved configuration,
calendar, output split and frozen settings are supplied rather than selected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import pandas as pd
import yaml
from omegaconf import OmegaConf

from safegrid.config.forecast_task import load_feature_tier
from safegrid.data.holdout import require_holdout_authorization
from safegrid.evaluation.frozen_models import file_sha256, verify_registered_inputs
from safegrid.federated.cold_start import cold_start_split, ditto_join, fine_tune, history_client
from safegrid.federated.donor_identity import donor_fingerprint
from safegrid.models.fed_residual_mlp import FedResidualMLP, parameter_bytes
from safegrid.models.lightgbm_model import LightGBMQuantileForecaster
from safegrid.training.seeds import set_seed
from scripts.run_cold_start import (
    adaptation_candidates,
    donor_bank,
    model_from_params,
    record_prediction,
    variant_name,
)
from scripts.run_leakage_audit import ROOT, read_cohort


def score_fold(job):
    import torch

    torch.set_num_threads(1)
    target, date, seed, histories, cell, cohort, output, sweep, gate, profile, scoring = job
    cfg = OmegaConf.create(scoring["config"])
    tier = load_feature_tier(cell)
    frame = read_cohort(Path(cohort), tier)
    history_observations = pd.read_parquet(
        scoring["calendar"], columns=["timestamp", "ba_id", "demand"]
    )
    out = Path(output) / scoring["split"] / target / date / f"seed{seed}"
    summary = out / ("sweep.json" if sweep else "gate.json" if gate else "metrics.json")
    if summary.is_file():
        return {"target": target, "date": date, "seed": seed, "cached": True}
    selected = scoring["selected"]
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
    # Cache exact training inputs, enabling legal pretraining while weather downloads.
    # No training, normalization, ordering or model budget changes.
    profile = {**profile, "cohort_sha256": donor_fingerprint(donors)}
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


def main(args):
    require_holdout_authorization(
        args.split, prereg=args.prereg, freeze=args.freeze, h1_receipt=args.h1_receipt
    )
    protocol = yaml.safe_load(args.prereg.read_text())
    verify_registered_inputs(ROOT, protocol)
    cold = protocol["cold_start"]
    cohort = args.leakage / "cohort/cold_start.parquet"
    # Only the cohort identity changes; training budgets and hyperparameters stay frozen.
    profile = dict(cold["donor_profile"])
    profile["cohort_sha256"] = file_sha256(cohort)
    source_bytes = b"".join(
        (ROOT / name).read_bytes()
        for name in (
            "safegrid/federated/cold_start.py",
            "safegrid/federated/loop.py",
            "safegrid/models/fed_residual_mlp.py",
        )
    )
    if hashlib.sha256(source_bytes).hexdigest() != profile["training_source_sha256"]:
        raise ValueError("Frozen cold-start training source changed")
    metadata = pd.read_parquet(cohort, columns=["ba_id"])
    if set(metadata.ba_id) != set(protocol["bas"]):
        raise ValueError("Cold-start registered BA cohort changed")
    scoring = {
        "split": args.split,
        "config": cold["config"],
        "selected": cold["selected_adaptation"]["settings"],
        "calendar": str(args.data / "calendar.parquet"),
    }
    jobs = [
        (
            ba,
            date,
            seed,
            cold["k_days"],
            cold["primary_cell"],
            str(cohort),
            str(args.output),
            False,
            False,
            profile,
            scoring,
        )
        for date in cold[f"{args.split}_onboarding"]
        for seed in cold["seeds"]
        for ba in protocol["bas"]
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / "execution_profile.json"
    settings = {
        "prereg_sha256": file_sha256(args.prereg),
        "split": args.split,
        "profile": profile,
        "scoring": scoring,
        "expected_folds": len(jobs),
    }
    if receipt.exists():
        if json.loads(receipt.read_text()) != settings:
            raise FileExistsError("Existing cold-start run has another profile")
    else:
        receipt.write_text(json.dumps(settings, indent=2))
    print(
        json.dumps(
            {"split": args.split, "folds": len(jobs), "workers": args.workers, "selection": False}
        ),
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(score_fold, job) for job in jobs]
        for number, future in enumerate(as_completed(futures), 1):
            print(
                json.dumps({"completed": number, "total": len(jobs), **future.result()}), flush=True
            )


if __name__ == "__main__":
    from safegrid.training.resources import cpu_workers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["H1", "H2"], required=True)
    parser.add_argument("--prereg", type=Path, default=ROOT / "configs/prereg_b.yaml")
    parser.add_argument("--freeze", type=Path, default=ROOT / "configs/freeze_b.json")
    parser.add_argument("--h1-receipt", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--leakage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cpu_workers())
    main(parser.parse_args())
