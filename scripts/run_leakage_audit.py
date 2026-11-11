"""Fit the leakage factorial on validation and save common-row predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import pandas as pd
from omegaconf import OmegaConf

from safegrid.config.forecast_task import load_feature_tier
from safegrid.data.holdout import require_holdout_authorization
from safegrid.data.leakage import load_leakage_frames
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.evaluation.leakage import per_ba_metrics
from safegrid.federated.factorial import fit_cell_arm
from safegrid.federated.validation import NeuralBudget

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("local_lgbm", "pooled_lgbm", "local", "centralized", "fedavg", "ditto")
CELLS = (
    "dfin_wobs", "dfin_wfcst", "dfin_wnone",
    "dfout_wobs", "dfout_wfcst", "dfout_wnone", "legacy_rowshift",
)


def budget_from_config() -> NeuralBudget:
    cfg = OmegaConf.load(ROOT / "configs/experiments/eia930_v5_gate.yaml")
    raw = OmegaConf.to_container(cfg.neural, resolve=True)
    raw["hidden"] = tuple(raw["hidden"])
    return NeuralBudget(**raw)


def save_predictions(
    out: Path, predictions: pd.DataFrame, stats: dict, frame: pd.DataFrame
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    means = frame.loc[frame["split"] == "train"].groupby("ba_id")["demand"].mean().to_dict()
    metrics = per_ba_metrics(predictions, means, BA_REPORTING_TIMEZONE)
    payload = {
        "per_ba": metrics, "median_nmae": median(row["nmae"] for row in metrics.values()),
        "budget": stats, "split": "val", "normalization": "mean training demand",
    }
    predictions.to_parquet(out / "predictions.parquet", index=False)
    (out / "metrics_per_ba.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    return payload


def run_job(job: tuple) -> dict:
    import torch

    torch.set_num_threads(1)
    cell, arm, seed, tuning, base = job
    base = Path(base)
    frame = pd.read_parquet(base / "cohort" / f"{cell}.parquet")
    tier = load_feature_tier(cell)
    plan = budget_from_config()
    selected_path = base / cell / arm / "selected_settings.json"
    out = base / cell / arm / f"seed{seed}"
    if (out / "metrics_per_ba.json").is_file() and (out / "predictions.parquet").is_file():
        return {"cell": cell, "arm": arm, "seed": seed, "cached": True}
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
            predictions, stats = fit_cell_arm(frame, tier, arm, plan, seed=0, settings=settings)
            means = frame[frame["split"] == "train"].groupby("ba_id")["demand"].mean().to_dict()
            metrics = per_ba_metrics(predictions, means, BA_REPORTING_TIMEZONE)
            score = median(row["nmae"] for row in metrics.values())
            logs.append({"settings": settings, "median_validation_nmae": score})
            if best is None or score < best[0]:
                best = score, settings, predictions, stats
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_path.write_text(json.dumps({
            "selected": best[1], "candidates": logs, "selection_seed": 0, "split": "val",
        }, indent=2))
        save_predictions(base / cell / arm / "seed0", best[2], best[3], frame)
        if seed == 0:
            return {"cell": cell, "arm": arm, "seed": seed, "median_nmae": best[0]}
    if arm in ARMS and not selected_path.exists():
        raise ValueError(f"Run validation selection for {cell}/{arm} before the multi-seed run")
    settings = json.loads(selected_path.read_text())["selected"] if selected_path.exists() else {}
    predictions, stats = fit_cell_arm(frame, tier, arm, plan, seed=seed, settings=settings)
    metrics = save_predictions(out, predictions, stats, frame)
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
    sources = [
        ROOT / "data/processed/eia930_v5_t0_development.parquet",
        ROOT / "configs/experiments/eia930_v5_gate.yaml",
        ROOT / "safegrid/federated/factorial.py",
        ROOT / "safegrid/federated/validation.py",
        ROOT / "safegrid/models/fed_residual_mlp.py",
        ROOT / "safegrid/federated/flower_client.py",
        ROOT / "safegrid/federated/loop.py",
        ROOT / "safegrid/data/leakage.py",
        *(ROOT / f"configs/tiers/{name}.yaml" for name in cells),
    ]
    if any(name.endswith("wobs") or name == "legacy_rowshift" for name in cells):
        sources.append(ROOT / "data/processed/eia930_v5_weather_approved.parquet")
    if any(name.endswith("wfcst") for name in cells):
        if args.forecast is None:
            raise ValueError("Forecast-weather cells require --forecast")
        sources.append(args.forecast)
    signature = {}
    for path in sources:
        with path.open("rb") as handle:
            signature[str(path)] = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest = base / "cohort/manifest.json"
    if manifest.is_file():
        prior = json.loads(manifest.read_text())
        if prior.get("sources") != signature:
            raise FileExistsError(
                "The existing output uses different inputs; choose a fresh output"
            )
    else:
        frames, _, report = load_leakage_frames(ROOT, cells, forecast_path=args.forecast)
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
    jobs = [
        (cell, arm, seed, args.tune, str(base))
        for cell in cells for arm in args.arms
        for seed in range(1 if arm.endswith("lgbm") else args.seeds)
    ]
    if args.workers == 1:
        for job in jobs:
            print(json.dumps(run_job(job)), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(run_job, jobs):
                print(json.dumps(result), flush=True)
    for arm in ("seasonal_naive", "eia_df"):
        for cell in cells:
            print(json.dumps(run_job((cell, arm, 0, False, str(base)))), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--split", choices=["val", "h1", "h2"], default="val")
    result.add_argument("--cells", nargs="+", choices=CELLS, default=list(CELLS))
    result.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    result.add_argument("--seeds", type=int, default=5)
    result.add_argument("--workers", type=int, default=1)
    result.add_argument("--tune", action="store_true")
    result.add_argument("--forecast", type=Path)
    result.add_argument("--output", type=Path, default=ROOT / "outputs/leakage")
    result.add_argument("--prereg", type=Path)
    result.add_argument("--freeze", type=Path)
    result.add_argument("--h1-receipt", type=Path)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
