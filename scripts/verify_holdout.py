"""Verify every prediction before writing an overall split-completion receipt."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from safegrid.config.leakage_protocol import ARMS
from safegrid.data.holdout import require_holdout_authorization
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.evaluation.frozen_models import file_sha256, verify_registered_inputs
from scripts.run_leakage_audit import ROOT


def verify_prediction_frame(prediction, expected, means, stored):
    keys = ["ba_id", "target_utc", "origin_utc"]
    actual = prediction.reset_index(drop=True)
    if "origin_utc" in expected and not expected.origin_utc.equals(expected.forecast_origin_utc):
        raise ValueError("Weather and task forecast-origin timestamps disagree")
    # HRRR joins retain origin_utc as well as the task's forecast_origin_utc.
    # Project named source fields before renaming, avoiding a duplicate origin key.
    truth = (
        expected[
            [
                "ba_id",
                "timestamp",
                "forecast_origin_utc",
                "demand",
                "demand_lag_168",
                "demand_forecast",
            ]
        ]
        .rename(columns={"timestamp": "target_utc", "forecast_origin_utc": "origin_utc"})
        .reset_index(drop=True)
    )
    if actual.duplicated(["ba_id", "target_utc"]).any():
        raise ValueError("Duplicate prediction keys")
    pd.testing.assert_frame_equal(actual[keys], truth[keys])
    np.testing.assert_array_equal(actual.y, truth.demand)
    np.testing.assert_array_equal(actual.seasonal_naive, truth.demand_lag_168)
    np.testing.assert_array_equal(actual.eia_df, truth.demand_forecast)
    if not np.isfinite(actual[["y", "yhat", "seasonal_naive"]].to_numpy()).all():
        raise ValueError("Nonfinite prediction or reference")
    if set(stored) != set(means) or set(actual.ba_id) != set(means):
        raise ValueError("Prediction BA coverage differs from registered normalization")
    for ba, rows in actual.groupby("ba_id"):
        mae = float(np.abs(rows.y.to_numpy() - rows.yhat.to_numpy()).mean())
        for field, value in [("mae", mae), ("nmae", mae / means[ba])]:
            if not np.isclose(value, stored[ba][field], rtol=1e-12, atol=1e-12):
                raise ValueError(f"Stored metric does not reproduce: {ba}/{field}")


def verify_full_history(base, split, protocol):
    records = []
    canonical = pd.read_parquet(base / "cohort/dfin_wobs.parquet")
    for sensitivity in [False, True]:
        cells = ["dfout_wfcst"] if sensitivity else list(protocol["leakage"]["cells"])
        reference = (
            pd.read_parquet(base / "cohort/primary_coverage.parquet") if sensitivity else canonical
        )
        expected = reference.loc[reference.split == split]
        for cell in cells:
            cohort = pd.read_parquet(
                base / "cohort" / ("primary_coverage.parquet" if sensitivity else f"{cell}.parquet")
            )
            means = cohort.loc[cohort.split == "train"].groupby("ba_id").demand.mean().to_dict()
            for arm in [*ARMS, "seasonal_naive", *([] if sensitivity else ["eia_df"])]:
                for seed in range(5 if arm in {"local", "centralized", "fedavg", "ditto"} else 1):
                    folder = (
                        base
                        / ("primary_coverage" if sensitivity else "main")
                        / cell
                        / arm
                        / f"seed{seed}"
                    )
                    path = folder / "predictions.parquet"
                    prediction = pd.read_parquet(path)
                    stored = json.loads((folder / "metrics_per_ba.json").read_text())
                    verify_prediction_frame(prediction, expected, means, stored["per_ba"])
                    receipt = json.loads((folder / "receipt.json").read_text())
                    if receipt["predictions_sha256"] != file_sha256(path) or receipt[
                        "metrics_sha256"
                    ] != file_sha256(folder / "metrics_per_ba.json"):
                        raise ValueError("Scoring output receipt checksum mismatch")
                    records.append(
                        {
                            "path": path.relative_to(ROOT).as_posix(),
                            "sha256": file_sha256(path),
                            "rows": len(prediction),
                        }
                    )
    if len(records) != 191:
        raise ValueError("Full-history scoring is incomplete")
    return records


def verify_cold_start(base, leakage, calendar, split, protocol):
    cold = protocol["cold_start"]
    source = pd.read_parquet(leakage / "cohort/cold_start.parquet")
    source = {ba: group for ba, group in source.groupby("ba_id")}
    raw = pd.read_parquet(calendar, columns=["ba_id", "timestamp", "demand"])
    raw = {ba: group for ba, group in raw.groupby("ba_id")}
    records = []
    for date in cold[f"{split}_onboarding"]:
        local = pd.Timestamp(date)
        for ba in cold["target_bas"]:
            zone = BA_REPORTING_TIMEZONE[ba]
            origin = local.tz_localize(zone).tz_convert("UTC")
            stop = (
                (local + pd.Timedelta(days=cold["window_local_days"]))
                .tz_localize(zone)
                .tz_convert("UTC")
            )
            expected = source[ba].loc[
                source[ba].timestamp.ge(origin) & source[ba].timestamp.lt(stop)
            ]
            for seed in cold["seeds"]:
                folder = base / split / ba / date / f"seed{seed}"
                metrics = json.loads((folder / "metrics.json").read_text())["metrics"]
                if len(metrics) != len(cold["k_days"]) * 11:
                    raise ValueError("Incomplete cold-start fold")
                for row in metrics:
                    k = row["k"]
                    start = (local - pd.Timedelta(days=k)).tz_localize(zone).tz_convert("UTC")
                    history = raw[ba].loc[
                        raw[ba].timestamp.ge(start)
                        & raw[ba].timestamp.le(origin - pd.Timedelta(hours=2))
                    ]
                    mean = float(history.demand.mean())
                    if not np.isclose(mean, row["normalization"], rtol=0, atol=1e-9):
                        raise ValueError("Cold-start normalization uses incorrect target history")
                    path = folder / f"k{k}" / row["arm"] / row["variant"] / "predictions.parquet"
                    prediction = pd.read_parquet(path)
                    verify_prediction_frame(prediction, expected, {ba: mean}, {ba: row})
                    records.append(
                        {
                            "path": path.relative_to(ROOT).as_posix(),
                            "sha256": file_sha256(path),
                            "rows": len(prediction),
                        }
                    )
    expected_count = (
        len(cold["target_bas"])
        * len(cold[f"{split}_onboarding"])
        * len(cold["seeds"])
        * len(cold["k_days"])
        * 11
    )
    if len(records) != expected_count or len({r["path"] for r in records}) != expected_count:
        raise ValueError("Cold-start prediction coverage is incomplete")
    return records


def main(args):
    args.root = args.root.resolve()
    require_holdout_authorization(
        args.split, prereg=args.prereg, freeze=args.freeze, h1_receipt=args.h1_receipt
    )
    protocol = yaml.safe_load(args.prereg.read_text())
    verify_registered_inputs(ROOT, protocol)
    digest = file_sha256(args.prereg)
    if (args.root / "completion.json").exists():
        raise FileExistsError("Retain the completed scoring receipt; never overwrite it")
    leakage = args.root / "leakage"
    cold = args.root / "cold_start"
    needed = [
        leakage / "tables/effects.csv",
        leakage / "tables/leakage_ladder.csv",
        leakage / "tables/claim_inflation.csv",
        cold / args.split / "hypotheses.csv",
        cold / args.split / "decomposition.csv",
    ]
    for path in needed:
        if not path.is_file():
            raise FileNotFoundError(f"Scoring analysis is incomplete: {path}")
    records = verify_full_history(leakage, args.split, protocol)
    records.extend(
        verify_cold_start(cold, leakage, args.root / "data/calendar.parquet", args.split, protocol)
    )
    required_files = len(records)
    control = json.loads((cold / args.split / "hybrid_control_proof.json").read_text())
    expected_controls = (
        len(protocol["bas"]) * len(protocol["cold_start"][f"{args.split}_onboarding"]) * 3 * 3
    )
    if len(control["files"]) != expected_controls:
        raise ValueError("Registered hybrid control is incomplete")
    for item in control["files"]:
        path = ROOT / item["path"]
        if file_sha256(path) != item["sha256"]:
            raise ValueError("Derived control checksum mismatch")
        for source in item["sources"].values():
            if file_sha256(ROOT / source["path"]) != source["sha256"]:
                raise ValueError("Derived-control source checksum mismatch")
        local = pd.read_parquet(ROOT / item["sources"]["local_lgbm"]["path"])
        pool = pd.read_parquet(ROOT / item["sources"]["pool_ft"]["path"])
        result = pd.read_parquet(path)
        np.testing.assert_array_equal(result.yhat, (local.yhat + pool.yhat) / 2)
        pd.testing.assert_frame_equal(result.drop(columns="yhat"), local.drop(columns="yhat"))
        records.append({"path": item["path"], "sha256": item["sha256"], "rows": len(result)})
    verification = args.root / "verification.json"
    verification.write_text(
        json.dumps(
            {
                "split": args.split,
                "prereg_sha256": digest,
                "prediction_files": len(records),
                "required_main_and_cold_start_files": required_files,
                "derived_secondary_control_files": expected_controls,
                "rows_verified": sum(r["rows"] for r in records),
                "checks": (
                    "Exact keys, UTC origins, truth, timestamp seasonal reference, EIA reference, "
                    "finite predictions; MAE/nMAE recomputed; raw legal k-day normalization checked"
                ),
                "files": records,
            },
            indent=2,
        )
    )
    receipt = {
        "split": args.split,
        "status": "complete",
        "prereg_sha256": digest,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "first_target_access": json.loads((args.root / "data/target_access.json").read_text()),
        "verification_sha256": file_sha256(verification),
        "analysis_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in needed},
        "prediction_files": len(records),
        "settings_changed_after_holdout_access": False,
    }
    with (args.root / "completion.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
    print(
        json.dumps(
            {k: receipt[k] for k in ["split", "status", "prereg_sha256", "prediction_files"]}
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["H1", "H2"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, default=ROOT / "configs/prereg_b.yaml")
    parser.add_argument("--freeze", type=Path, default=ROOT / "configs/freeze_b.json")
    parser.add_argument("--h1-receipt", type=Path)
    main(parser.parse_args())
