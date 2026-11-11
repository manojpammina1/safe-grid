"""Fit the leakage factorial on validation and save common-row predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from safegrid.config.forecast_task import load_feature_tier
from safegrid.data.holdout import read_development, require_holdout_authorization
from safegrid.data.leakage import load_leakage_frames
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.evaluation.leakage import per_ba_metrics
from safegrid.federated.factorial import fit_cell_arm
from safegrid.federated.validation import NeuralBudget
from safegrid.training.resources import cpu_workers

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("local_lgbm", "pooled_lgbm", "local", "centralized", "fedavg", "ditto")
CELLS = (
    "dfin_wobs",
    "dfin_wfcst",
    "dfin_wnone",
    "dfout_wobs",
    "dfout_wfcst",
    "dfout_wnone",
    "legacy_rowshift",
)


def budget_from_config() -> NeuralBudget:
    cfg = OmegaConf.load(ROOT / "configs/experiments/eia930_v5_gate.yaml")
    raw = OmegaConf.to_container(cfg.neural, resolve=True)
    raw["hidden"] = tuple(raw["hidden"])
    return NeuralBudget(**raw)


def read_cohort(path: Path, tier) -> pd.DataFrame:
    """Project out other weather tiers and archive metadata before making copies."""
    columns = list(
        dict.fromkeys(
            [
                "timestamp",
                "forecast_origin_utc",
                "ba_id",
                "split",
                "demand",
                "demand_forecast",
                "demand_lag_168",
                tier.residual_base,
                *tier.allowed_columns,
            ]
        )
    )
    return pd.read_parquet(path, columns=columns)


def timestamp_reference(base: Path, frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "ba_id",
        "timestamp",
        "split",
        "demand",
        "demand_lag_168",
        "demand_forecast",
        "forecast_origin_utc",
    ]
    canonical = base / "cohort/dfin_wobs.parquet"
    reference = (
        pd.read_parquet(canonical, columns=columns)
        if canonical.is_file()
        else read_development(ROOT / "data/processed/eia930_v5_t0_development.parquet", columns)
    )
    result = frame[["ba_id", "timestamp"]].merge(
        reference, on=["ba_id", "timestamp"], how="left", validate="one_to_one"
    )
    np.testing.assert_array_equal(result.demand.to_numpy(), frame.demand.to_numpy())
    return result


def save_predictions(
    out: Path,
    predictions: pd.DataFrame,
    stats: dict,
    frame: pd.DataFrame,
    reference_frame: pd.DataFrame | None = None,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    means = frame.loc[frame["split"] == "train"].groupby("ba_id")["demand"].mean().to_dict()
    reference = frame if reference_frame is None else reference_frame
    train = reference.loc[reference["split"] == "train"]
    canonical = reference.loc[reference.split == "val"].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        predictions[["ba_id", "target_utc"]].reset_index(drop=True),
        canonical[["ba_id", "timestamp"]].rename(columns={"timestamp": "target_utc"}),
    )
    predictions = predictions.copy()
    predictions["seasonal_naive"] = canonical.demand_lag_168.to_numpy()
    scale = (
        train.assign(error=(train.demand - train.demand_lag_168).abs())
        .groupby("ba_id")
        .error.mean()
        .to_dict()
    )
    metrics = per_ba_metrics(predictions, means, BA_REPORTING_TIMEZONE, scale)
    payload = {
        "per_ba": metrics,
        "median_nmae": median(row["nmae"] for row in metrics.values()),
        "budget": stats,
        "split": "val",
        "normalization": "mean training demand",
        "mase_denominator": "mean absolute 168-hour seasonal error on training rows",
    }
    predictions.to_parquet(out / "predictions.parquet", index=False)
    (out / "metrics_per_ba.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    return payload


def run_job(job: tuple) -> dict:
    import torch

    torch.set_num_threads(1)
    cell, arm, seed, tuning, base = job
    base = Path(base)
    selected_path = base / cell / arm / "selected_settings.json"
    out = base / cell / arm / f"seed{seed}"
    if (out / "metrics_per_ba.json").is_file() and (out / "predictions.parquet").is_file():
        return {"cell": cell, "arm": arm, "seed": seed, "cached": True}
    tier = load_feature_tier(cell)
    frame = read_cohort(base / "cohort" / f"{cell}.parquet", tier)
    plan = budget_from_config()
    if tuning and not selected_path.exists():
        if arm in {"local_lgbm", "pooled_lgbm"}:
            candidates = [{"leaves": value} for value in (31, 63)]
        else:
            candidates = [
                {"lr": lr, **({"ditto_lambda": strength} if arm == "ditto" else {})}
                for lr in (0.001, 0.003, 0.005, 0.01)
                for strength in ((0.01, 0.1, 1.0) if arm == "ditto" else (plan.ditto_lambda,))
            ]
        best = None
        logs = []
        for settings in candidates:
            started = perf_counter()
            predictions, stats = fit_cell_arm(frame, tier, arm, plan, seed=0, settings=settings)
            stats["fit_seconds"] = perf_counter() - started
            means = frame[frame["split"] == "train"].groupby("ba_id")["demand"].mean().to_dict()
            metrics = per_ba_metrics(predictions, means, BA_REPORTING_TIMEZONE)
            score = median(row["nmae"] for row in metrics.values())
            logs.append({"settings": settings, "median_validation_nmae": score, "budget": stats})
            if best is None or score < best[0]:
                best = score, settings, predictions, stats
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_path.write_text(
            json.dumps(
                {
                    "selected": best[1],
                    "candidates": logs,
                    "selection_seed": 0,
                    "split": "val",
                },
                indent=2,
            )
        )
        reference = timestamp_reference(base, frame) if cell == "legacy_rowshift" else None
        save_predictions(base / cell / arm / "seed0", best[2], best[3], frame, reference)
        if seed == 0:
            return {"cell": cell, "arm": arm, "seed": seed, "median_nmae": best[0]}
    if arm in ARMS and not selected_path.exists():
        raise ValueError(f"Run validation selection for {cell}/{arm} before the multi-seed run")
    settings = json.loads(selected_path.read_text())["selected"] if selected_path.exists() else {}
    started = perf_counter()
    reference = timestamp_reference(base, frame) if cell == "legacy_rowshift" else None
    fit_frame = reference if reference is not None and arm == "seasonal_naive" else frame
    predictions, stats = fit_cell_arm(fit_frame, tier, arm, plan, seed=seed, settings=settings)
    stats["fit_seconds"] = perf_counter() - started
    metrics = save_predictions(out, predictions, stats, frame, reference)
    return {"cell": cell, "arm": arm, "seed": seed, "median_nmae": metrics["median_nmae"]}


def run(args: argparse.Namespace) -> None:
    split = {"val": "val", "h1": "H1", "h2": "H2"}[args.split]
    require_holdout_authorization(
        split, prereg=args.prereg, freeze=args.freeze, h1_receipt=args.h1_receipt
    )
    if split != "val":
        raise PermissionError("This development runner requires a separately approved scoring run")
    if args.tune and args.seeds != 1:
        raise ValueError("Select on seed 0 first with --tune --seeds 1")
    cells = args.cells
    base = args.output
    manifest = base / "cohort/manifest.json"
    cohort_cells = list(json.loads(manifest.read_text())["rows"]) if manifest.is_file() else cells
    if set(cells) - set(cohort_cells):
        raise ValueError("Requested cells are absent from the prepared common cohort")
    sources = [
        ROOT / "data/processed/eia930_v5_t0_development.parquet",
        ROOT / "configs/experiments/eia930_v5_gate.yaml",
        ROOT / "safegrid/federated/factorial.py",
        ROOT / "safegrid/federated/validation.py",
        ROOT / "safegrid/models/fed_residual_mlp.py",
        ROOT / "safegrid/federated/flower_client.py",
        ROOT / "safegrid/federated/loop.py",
        ROOT / "safegrid/data/leakage.py",
        *(ROOT / f"configs/tiers/{name}.yaml" for name in cohort_cells),
    ]
    if any(name.endswith("wobs") or name == "legacy_rowshift" for name in cohort_cells):
        sources.append(ROOT / "data/processed/eia930_v5_weather_approved.parquet")
    if any(name.endswith("wfcst") for name in cohort_cells):
        if args.forecast is None:
            raise ValueError("Forecast-weather cells require --forecast")
        sources.append(args.forecast)
    signature = {}
    for path in sources:
        with path.open("rb") as handle:
            signature[str(path)] = hashlib.file_digest(handle, "sha256").hexdigest()
    if manifest.is_file():
        prior = json.loads(manifest.read_text())
        if prior.get("sources") != signature:
            raise FileExistsError(
                "The existing output uses different inputs; choose a fresh output"
            )
    else:
        frames, _, report = load_leakage_frames(ROOT, cohort_cells, forecast_path=args.forecast)
        cohort = base / "cohort"
        cohort.mkdir(parents=True, exist_ok=True)
        for name, frame in frames.items():
            frame.to_parquet(cohort / f"{name}.parquet", index=False)
        report["tier_sha256"] = {
            name: hashlib.sha256((ROOT / f"configs/tiers/{name}.yaml").read_bytes()).hexdigest()
            for name in cells
        }
        report["sources"] = signature
        (cohort / "manifest.json").write_text(json.dumps(report, indent=2))
    if args.prepare_only:
        print(json.dumps({"prepared_cohort": str(manifest), "cells": cells}), flush=True)
        return
    jobs = [
        (cell, arm, seed, args.tune, str(base))
        for cell in cells
        for arm in args.arms
        for seed in range(1 if arm.endswith("lgbm") else args.seeds)
    ]
    requested = len(jobs)
    jobs = [
        job
        for job in jobs
        if not all(
            (base / job[0] / job[1] / f"seed{job[2]}" / filename).is_file()
            for filename in ("predictions.parquet", "metrics_per_ba.json")
        )
    ]
    print(
        json.dumps(
            {
                "requested_jobs": requested,
                "cached_jobs": requested - len(jobs),
                "pending_jobs": len(jobs),
                "workers": min(args.workers, len(jobs)),
            }
        ),
        flush=True,
    )
    if args.workers == 1:
        for job in jobs:
            print(json.dumps(run_job(job)), flush=True)
    elif jobs:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            futures = [pool.submit(run_job, job) for job in jobs]
            for completed, future in enumerate(as_completed(futures), start=1):
                print(
                    json.dumps({**future.result(), "completed": completed, "total": len(jobs)}),
                    flush=True,
                )
    for arm in ("seasonal_naive", "eia_df"):
        for cell in cells:
            print(json.dumps(run_job((cell, arm, 0, False, str(base)))), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--split", choices=["val", "h1", "h2"], default="val")
    result.add_argument("--cells", nargs="+", choices=CELLS, default=list(CELLS))
    result.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    result.add_argument("--seeds", type=int, default=5)
    result.add_argument("--workers", type=int, default=cpu_workers())
    result.add_argument("--prepare-only", action="store_true")
    result.add_argument("--tune", action="store_true")
    result.add_argument("--forecast", type=Path)
    result.add_argument("--output", type=Path, default=ROOT / "outputs/leakage")
    result.add_argument("--prereg", type=Path)
    result.add_argument("--freeze", type=Path)
    result.add_argument("--h1-receipt", type=Path)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
