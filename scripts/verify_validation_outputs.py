"""Check saved validation predictions against development-only truth and metadata."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from safegrid.config.leakage_protocol import ARMS, CELLS
from safegrid.data.noaa import BA_REPORTING_TIMEZONE

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def development_truth(path):
    metadata = pd.read_parquet(path, columns=["ba_id", "timestamp", "split"])
    if not set(metadata.split).issubset({"train", "val"}):
        raise PermissionError("Unexpected split in development cohort")
    for ba, rows in metadata.groupby("ba_id"):
        local_day = rows.timestamp.dt.tz_convert(BA_REPORTING_TIMEZONE[ba]).dt.date
        if max(local_day) > pd.Timestamp("2024-12-31").date():
            raise PermissionError("Sealed dates in the development cohort")
    return pd.read_parquet(path, filters=[("split", "=", "val")])


def checked_prediction(path, truth):
    metadata = pd.read_parquet(path, columns=["ba_id", "target_utc", "origin_utc"])
    expected = (
        truth[["ba_id", "timestamp", "forecast_origin_utc"]]
        .rename(columns={"timestamp": "target_utc", "forecast_origin_utc": "origin_utc"})
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(metadata, expected)
    if metadata.duplicated(["ba_id", "target_utc"]).any():
        raise ValueError(f"Duplicate prediction keys: {path}")
    prediction = pd.read_parquet(path, columns=["y", "yhat"])
    np.testing.assert_array_equal(prediction.y.to_numpy(), truth.demand.to_numpy())
    if not np.isfinite(prediction.to_numpy()).all():
        raise ValueError(f"Nonfinite saved predictions: {path}")
    return prediction


def verify(leakage_only=False):
    base = ROOT / "outputs/leakage"
    cohort = base / "cohort/dfin_wobs.parquet"
    signature = {"cohort_sha256": digest(cohort), "verifier_sha256": digest(Path(__file__))}
    cache = base / "prediction_integrity.json"
    entries = []
    if cache.exists():
        previous = json.loads(cache.read_text())
        if previous["signature"] == signature and all(
            digest(ROOT / item["path"]) == item["sha256"] for item in previous["files"]
        ):
            entries = previous["files"]
    if not entries:
        truth = development_truth(cohort)
        for cell in CELLS:
            for arm in (*ARMS, "seasonal_naive", "eia_df"):
                for seed in range(5 if arm in {"local", "centralized", "fedavg", "ditto"} else 1):
                    path = base / cell / arm / f"seed{seed}/predictions.parquet"
                    checked_prediction(path, truth)
                    entries.append(
                        {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
                    )
            print(json.dumps({"verified_leakage_cell": cell, "files": len(entries)}), flush=True)
        cache.write_text(json.dumps({"signature": signature, "files": entries}, indent=2))
    if len(entries) != 168:
        raise ValueError("Expected 168 verified leakage prediction files")
    if leakage_only:
        print(
            json.dumps({"verified_leakage_files": len(entries), "receipt": str(cache)}), flush=True
        )
        return
    sensitivity = ROOT / "outputs/leakage_primary_sensitivity"
    sensitivity_truth = development_truth(sensitivity / "cohort/dfout_wfcst.parquet")
    sensitivity_count = 0
    for arm in (*ARMS, "seasonal_naive"):
        for seed in range(5 if arm in {"local", "centralized", "fedavg", "ditto"} else 1):
            path = sensitivity / "dfout_wfcst" / arm / f"seed{seed}/predictions.parquet"
            checked_prediction(path, sensitivity_truth)
            entries.append({"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})
            sensitivity_count += 1
    primary = development_truth(base / "cohort/dfout_wfcst.parquet")
    folder = ROOT / "outputs/cold_start/val"
    summaries = sorted(folder.glob("*/*/seed*/metrics.json"))
    if len(summaries) != 240:
        raise ValueError(f"Expected 240 complete cold-start folds, found {len(summaries)}")
    rows = 0
    per_origin = {}
    for summary in summaries:
        metrics = json.loads(summary.read_text())["metrics"]
        if len(metrics) != 33:
            raise ValueError(f"Expected 33 selected arm/history rows in {summary}")
        for metric in metrics:
            ba, date = metric["ba_id"], metric["onboarding"]
            key = ba, date
            if key not in per_origin:
                local = pd.Timestamp(date)
                first = local.tz_localize(BA_REPORTING_TIMEZONE[ba]).tz_convert("UTC")
                last = (
                    (local + pd.Timedelta(days=56))
                    .tz_localize(BA_REPORTING_TIMEZONE[ba])
                    .tz_convert("UTC")
                )
                per_origin[key] = primary[
                    (primary.ba_id == ba) & primary.timestamp.ge(first) & primary.timestamp.lt(last)
                ].reset_index(drop=True)
            truth = per_origin[key]
            path = (
                summary.parent
                / f"k{metric['k']}"
                / metric["arm"]
                / metric["variant"]
                / "predictions.parquet"
            )
            prediction = checked_prediction(path, truth)
            mae = float((prediction.y - prediction.yhat).abs().mean())
            np.testing.assert_allclose(mae, metric["mae"], rtol=1e-12)
            np.testing.assert_allclose(mae / metric["normalization"], metric["nmae"], rtol=1e-12)
            entries.append({"path": str(path.relative_to(ROOT)), "sha256": digest(path)})
            rows += 1
        if rows % 990 == 0:
            print(json.dumps({"verified_cold_start_arm_fold_rows": rows}), flush=True)
    receipt = {
        "split": "validation local-calendar 2024 only",
        "leakage_prediction_files": 168,
        "coverage_sensitivity_prediction_files": sensitivity_count,
        "cold_start_arm_fold_rows": rows,
        "cold_start_folds": len(summaries),
        "cold_start_origins": len(per_origin),
        "target_checks": (
            "metadata matched before target reads; exact truth, finite predictions, "
            "no duplicate keys; cold-start MAE/nMAE recomputed"
        ),
        "prediction_files": entries,
    }
    (ROOT / "outputs/validation_verification.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({key: value for key, value in receipt.items() if key != "prediction_files"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leakage-only", action="store_true")
    verify(parser.parse_args().leakage_only)
