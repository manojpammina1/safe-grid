"""Recover exact validation-selected weights, with no holdout access or tuning."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml

from safegrid.config.forecast_task import load_feature_tier
from safegrid.data.holdout import require_holdout_authorization
from safegrid.evaluation.frozen_models import file_sha256, predict_frozen
from safegrid.federated.partitions import build_all_clients
from safegrid.federated.validation import fit_validation_neural_arm
from safegrid.models.lightgbm_model import LightGBMQuantileForecaster
from scripts.run_leakage_audit import ROOT, budget_from_config, read_cohort


def train_job(job):
    import torch

    torch.set_num_threads(1)
    cell, arm, seed, source, output, settings, checkpoint, prereg_hash = job
    directory = Path(output) / cell / arm / f"seed{seed}"
    model_path = directory / "model.joblib"
    receipt_path = directory / "receipt.json"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        assert receipt["prereg_sha256"] == prereg_hash
        assert receipt["model_sha256"] == file_sha256(model_path)
        return {"cell": cell, "arm": arm, "seed": seed, "cached": True}
    if model_path.exists():
        raise FileExistsError(
            f"Unreceipted model; retain and choose another destination: {model_path}"
        )
    tier = load_feature_tier(cell)
    frame = read_cohort(Path(source) / "cohort" / f"{cell}.parquet", tier)
    if set(frame.split) != {"train", "val"}:
        raise PermissionError("Model recovery accepts development rows only")
    rows = frame.loc[frame.split == "val"].copy()
    started = perf_counter()
    artifact = {"features": tier.resolve(frame.columns), "base": tier.residual_base, "arm": arm}
    if arm.endswith("lgbm"):
        artifact.update(kind="tree", bas=sorted(frame.ba_id.unique()), models={})
        if arm == "pooled_lgbm":
            indicators = pd.get_dummies(frame.ba_id, prefix="ba", dtype=float)
            data = pd.concat([frame, indicators], axis=1)
            features = artifact["features"] + indicators.columns.tolist()
            groups = [("pooled", data)]
        else:
            features = artifact["features"]
            groups = frame.groupby("ba_id")
        for ba, group in groups:
            train = group.loc[group.split == "train"]
            model = LightGBMQuantileForecaster(
                quantiles=[0.5],
                feature_cols=features,
                random_state=seed,
                num_leaves=settings["leaves"],
                n_jobs=1,
            )
            model.fit(train[features], train.demand)
            artifact["models"][ba] = model
        stats = {"selected": settings}
    else:
        clients = build_all_clients(frame, tier=tier, include_test=False, preassigned_splits=True)
        plan = replace(budget_from_config(), **settings)
        models, stats = fit_validation_neural_arm(
            arm, clients, plan, seed=seed, normalization="training"
        )
        selected = stats.get("selected_round", stats.get("selected_epochs"))
        if selected != checkpoint:
            raise ValueError(f"Validation checkpoint failed to reproduce: {cell}/{arm}/{seed}")
        artifact.update(
            kind="neural",
            hidden=list(plan.hidden),
            parameters={
                ba: [p.copy() for p in model.get_parameters()] for ba, model in models.items()
            },
            scalers={ba: client.scaler for ba, client in clients.items()},
        )
    predicted = predict_frozen(artifact, rows)
    previous = pd.read_parquet(Path(source) / cell / arm / f"seed{seed}/predictions.parquet")
    pd.testing.assert_frame_equal(
        rows[["ba_id", "timestamp"]]
        .reset_index(drop=True)
        .rename(columns={"timestamp": "target_utc"}),
        previous[["ba_id", "target_utc"]].reset_index(drop=True),
    )
    np.testing.assert_allclose(predicted, previous.yhat.to_numpy(), rtol=0, atol=1e-6)
    maximum_error = float(np.max(np.abs(predicted - previous.yhat.to_numpy())))
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    receipt = {
        "cell": cell,
        "arm": arm,
        "seed": seed,
        "prereg_sha256": prereg_hash,
        "model_sha256": file_sha256(model_path),
        "validation_max_abs_difference_mw": maximum_error,
        "cohort_sha256": file_sha256(Path(source) / "cohort" / f"{cell}.parquet"),
        "validation_prediction_sha256": file_sha256(
            Path(source) / cell / arm / f"seed{seed}/predictions.parquet"
        ),
        "fit_seconds": perf_counter() - started,
        "budget": stats,
        "training": "Registered 2022-2023 rows; checkpoint selection/reproduction on 2024 only",
    }
    with receipt_path.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
    return {
        key: receipt[key]
        for key in ["cell", "arm", "seed", "fit_seconds", "validation_max_abs_difference_mw"]
    }


def main(args):
    require_holdout_authorization("H1", prereg=args.prereg, freeze=args.freeze)
    protocol = yaml.safe_load(args.prereg.read_text())
    for name, expected in protocol["source_sha256_lf_normalized"].items():
        import hashlib

        if (
            hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != expected
        ):
            raise ValueError(f"Frozen source changed: {name}")
    jobs = []
    for sensitivity in (False, True):
        source = ROOT / (
            "outputs/leakage_primary_sensitivity" if sensitivity else "outputs/leakage"
        )
        output = args.output / ("primary_coverage" if sensitivity else "main")
        cells = ["dfout_wfcst"] if sensitivity else list(protocol["leakage"]["cells"])
        checkpoints = protocol["primary_coverage_sensitivity" if sensitivity else "leakage"][
            "frozen_checkpoints"
        ]
        for cell in cells:
            for arm, settings in protocol["leakage"]["selected_settings"][cell].items():
                for seed in range(1 if arm.endswith("lgbm") else 5):
                    checkpoint = next(
                        (
                            r["selected"]
                            for r in checkpoints
                            if r["arm"] == arm
                            and r["seed"] == seed
                            and (sensitivity or r["cell"] == cell)
                        ),
                        None,
                    )
                    jobs.append(
                        (
                            cell,
                            arm,
                            seed,
                            str(source),
                            str(output),
                            settings,
                            checkpoint,
                            file_sha256(args.prereg),
                        )
                    )
    print(
        json.dumps({"jobs": len(jobs), "workers": args.workers, "holdout_access": False}),
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(train_job, job) for job in jobs]
        for number, future in enumerate(as_completed(futures), 1):
            print(
                json.dumps({"completed": number, "total": len(jobs), **future.result()}), flush=True
            )


if __name__ == "__main__":
    from safegrid.training.resources import cpu_workers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prereg", type=Path, default=ROOT / "configs/prereg_b.yaml")
    parser.add_argument("--freeze", type=Path, default=ROOT / "configs/freeze_b.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/frozen_models")
    parser.add_argument("--workers", type=int, default=cpu_workers())
    main(parser.parse_args())
