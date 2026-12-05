"""Score approved H1/H2 with recovered models; no fitting or selection API."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from safegrid.config.leakage_protocol import ARMS
from safegrid.data.holdout import require_holdout_authorization
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.data.scoring import assemble_scoring_frames, check_development_reproduction
from safegrid.evaluation.frozen_models import file_sha256, predict_frozen, verify_registered_inputs
from safegrid.evaluation.leakage import per_ba_metrics
from safegrid.federated.factorial import make_predictions

ROOT = Path(__file__).resolve().parents[1]


def prepare(args, protocol):
    folder = args.output
    sources = {
        str(args.data / name): file_sha256(args.data / name)
        for name in ["calendar.parquet", "observed_weather.parquet", "hrrr.parquet"]
    }
    manifest = folder / "cohort/manifest.json"
    if manifest.is_file():
        saved = json.loads(manifest.read_text())
        if saved["prereg_sha256"] != file_sha256(args.prereg):
            raise ValueError("Output belongs to a different preregistration")
        if saved["sources"] != sources:
            raise ValueError("Scoring source inputs changed")
        for name, digest in saved["cohort_sha256"].items():
            if file_sha256(folder / "cohort" / name) != digest:
                raise ValueError("Prepared cohort changed")
        return
    frames, primary = assemble_scoring_frames(
        ROOT, args.data, args.split, list(protocol["leakage"]["cells"])
    )
    frames["primary_coverage"] = primary
    output = folder / "cohort"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "split": args.split,
        "prereg_sha256": file_sha256(args.prereg),
        "development_exactly_reproduced": True,
        "rows": {},
        "cohort_sha256": {},
        "sources": sources,
    }
    for name, frame in frames.items():
        source = ROOT / (
            "outputs/leakage_primary_sensitivity/cohort/dfout_wfcst.parquet"
            if name == "primary_coverage"
            else f"outputs/leakage/cohort/{name}.parquet"
        )
        check_development_reproduction(
            frame, source, "dfout_wfcst" if name == "primary_coverage" else name
        )
        score = frame.loc[frame.split == args.split]
        if set(score.ba_id) != set(protocol["bas"]):
            raise ValueError("Registered scoring cohort is incomplete")
        # Full-history models never train on 2024 or previous holdout values.
        train = pd.read_parquet(source)
        train = train.loc[train.split == "train"]
        combined = pd.concat([train, score], ignore_index=True)
        path = output / f"{name}.parquet"
        if path.exists():
            raise FileExistsError(f"Retain partial cohort and choose a fresh output: {path}")
        combined.to_parquet(path, index=False)
        report["rows"][name] = score.groupby("ba_id").size().to_dict()
        report["cohort_sha256"][path.name] = file_sha256(path)
    # Cold-start donor fits require all causally available development/earlier years.
    # Keep these separately from the fixed full-history training split.
    cold_start = output / "cold_start.parquet"
    frames["dfout_wfcst"].to_parquet(cold_start, index=False)
    report["cohort_sha256"][cold_start.name] = file_sha256(cold_start)
    manifest.write_text(json.dumps(report, indent=2))


def score_job(job):
    import torch

    torch.set_num_threads(1)
    cell, arm, seed, sensitivity, split, output, models, prereg_hash = job
    base = Path(output)
    cohort_name = "primary_coverage" if sensitivity else cell
    out = base / ("primary_coverage" if sensitivity else "main") / cell / arm / f"seed{seed}"
    receipt_path = out / "receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        assert receipt["prereg_sha256"] == prereg_hash
        assert receipt["predictions_sha256"] == file_sha256(out / "predictions.parquet")
        return {"cell": cohort_name, "arm": arm, "seed": seed, "cached": True}
    if (out / "predictions.parquet").exists():
        raise FileExistsError("Unreceipted predictions retained; inspect without overwriting")
    frame = pd.read_parquet(base / "cohort" / f"{cohort_name}.parquet")
    rows = (
        frame.loc[frame.split == split].sort_values(["ba_id", "timestamp"]).reset_index(drop=True)
    )
    train = frame.loc[frame.split == "train"]
    reference = pd.read_parquet(
        base / "cohort" / ("primary_coverage.parquet" if sensitivity else "dfin_wobs.parquet")
    )
    canonical = (
        reference.loc[reference.split == split]
        .sort_values(["ba_id", "timestamp"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(rows[["ba_id", "timestamp"]], canonical[["ba_id", "timestamp"]])
    if arm in {"seasonal_naive", "eia_df"}:
        prediction = canonical[
            "demand_lag_168" if arm == "seasonal_naive" else "demand_forecast"
        ].to_numpy()
        stats = {"gradient_steps": 0}
    else:
        model_folder = (
            Path(models)
            / ("primary_coverage" if sensitivity else "main")
            / cell
            / arm
            / f"seed{seed}"
        )
        model_receipt = json.loads((model_folder / "receipt.json").read_text())
        if model_receipt["prereg_sha256"] != prereg_hash or model_receipt[
            "model_sha256"
        ] != file_sha256(model_folder / "model.joblib"):
            raise ValueError("Frozen model integrity failed")
        prediction = predict_frozen(joblib.load(model_folder / "model.joblib"), rows)
        stats = model_receipt["budget"]
    result = make_predictions(rows, prediction)
    result["seasonal_naive"] = canonical.demand_lag_168.to_numpy()
    if not np.isfinite(result[["y", "yhat", "seasonal_naive"]].to_numpy()).all():
        raise ValueError("Nonfinite scoring predictions")
    if not sensitivity and not np.isfinite(result.eia_df).all():
        raise ValueError("Main common cohort needs a complete EIA comparator")
    means = train.groupby("ba_id").demand.mean().to_dict()
    training_reference = reference.loc[reference.split == "train"]
    scales = (
        training_reference.assign(error=lambda x: (x.demand - x.demand_lag_168).abs())
        .groupby("ba_id")
        .error.mean()
        .to_dict()
    )
    metrics = per_ba_metrics(result, means, BA_REPORTING_TIMEZONE, scales)
    out.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out / "predictions.parquet", index=False)
    payload = {
        "split": split,
        "normalization": "mean registered training demand",
        "per_ba": metrics,
        "budget": stats,
        "prereg_sha256": prereg_hash,
    }
    (out / "metrics_per_ba.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    receipt_path.write_text(
        json.dumps(
            {
                "prereg_sha256": prereg_hash,
                "split": split,
                "predictions_sha256": file_sha256(out / "predictions.parquet"),
                "metrics_sha256": file_sha256(out / "metrics_per_ba.json"),
                "scored_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
    )
    return {"cell": cohort_name, "arm": arm, "seed": seed, "rows": len(result)}


def main(args):
    require_holdout_authorization(
        args.split, prereg=args.prereg, freeze=args.freeze, h1_receipt=args.h1_receipt
    )
    protocol = yaml.safe_load(args.prereg.read_text())
    verify_registered_inputs(ROOT, protocol)
    digest = file_sha256(args.prereg)
    # Every model must exist and reproduce validation before any scoring targets open.
    for sensitivity in [False, True]:
        cells = ["dfout_wfcst"] if sensitivity else list(protocol["leakage"]["cells"])
        for cell in cells:
            for arm in ARMS:
                for seed in range(1 if arm.endswith("lgbm") else 5):
                    folder = (
                        args.models
                        / ("primary_coverage" if sensitivity else "main")
                        / cell
                        / arm
                        / f"seed{seed}"
                    )
                    receipt = json.loads((folder / "receipt.json").read_text())
                    if (
                        receipt["prereg_sha256"] != digest
                        or receipt["model_sha256"] != file_sha256(folder / "model.joblib")
                        or receipt["validation_max_abs_difference_mw"] > 1e-6
                    ):
                        raise ValueError("Incomplete frozen model recovery")
    prepare(args, protocol)
    if args.prepare_only:
        return
    jobs = []
    for sensitivity in [False, True]:
        cells = ["dfout_wfcst"] if sensitivity else list(protocol["leakage"]["cells"])
        for cell in cells:
            for arm in [*ARMS, "seasonal_naive", *([] if sensitivity else ["eia_df"])]:
                for seed in range(5 if arm in {"local", "centralized", "fedavg", "ditto"} else 1):
                    jobs.append(
                        (
                            cell,
                            arm,
                            seed,
                            sensitivity,
                            args.split,
                            str(args.output),
                            str(args.models),
                            digest,
                        )
                    )
    print(json.dumps({"scoring_jobs": len(jobs), "split": args.split}), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for number, result in enumerate(pool.map(score_job, jobs), 1):
            print(json.dumps({"completed": number, **result}), flush=True)
    (args.output / "full_history_completion.json").write_text(
        json.dumps(
            {
                "status": "full_history_complete",
                "split": args.split,
                "prereg_sha256": digest,
                "jobs": len(jobs),
                "code_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "note": (
                    "This is not the H1 completion receipt; cold-start scoring and "
                    "verification are also required."
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["H1", "H2"], required=True)
    parser.add_argument("--prereg", type=Path, default=ROOT / "configs/prereg_b.yaml")
    parser.add_argument("--freeze", type=Path, default=ROOT / "configs/freeze_b.json")
    parser.add_argument("--h1-receipt", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=ROOT / "outputs/frozen_models")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args())
