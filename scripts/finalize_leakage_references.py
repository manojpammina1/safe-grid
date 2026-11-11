"""Preserve and correct legacy-cell comparator metadata without refitting models."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from safegrid.config.forecast_task import load_feature_tier
from scripts.run_leakage_audit import ROOT, read_cohort, save_predictions


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def finalize(base):
    reference = read_cohort(base / "cohort/dfin_wobs.parquet", load_feature_tier("dfin_wobs"))
    legacy = read_cohort(
        base / "cohort/legacy_rowshift.parquet", load_feature_tier("legacy_rowshift")
    )
    expected = reference.loc[reference.split == "val", "demand_lag_168"].to_numpy()
    corrections = []
    for path in sorted((base / "legacy_rowshift").glob("*/seed*/predictions.parquet")):
        metrics = path.parent / "metrics_per_ba.json"
        before = json.loads(metrics.read_text())
        predictions = pd.read_parquet(path)
        arm = path.parent.parent.name
        if np.array_equal(predictions.seasonal_naive, expected) and (
            arm != "seasonal_naive" or np.array_equal(predictions.yhat, expected)
        ):
            continue
        archive = base / "reference_corrections" / digest(path)
        archive.mkdir(parents=True, exist_ok=True)
        for original in (path, metrics):
            saved = archive / original.name
            if saved.exists() and digest(saved) != digest(original):
                raise FileExistsError(f"Different preserved artifact: {saved}")
            if not saved.exists():
                shutil.copyfile(original, saved)
        model_before = predictions.yhat.to_numpy().copy()
        if arm == "seasonal_naive":
            predictions["yhat"] = expected
        after = save_predictions(path.parent, predictions, before["budget"], legacy, reference)
        if arm != "seasonal_naive":
            np.testing.assert_array_equal(pd.read_parquet(path).yhat, model_before)
            assert after["median_nmae"] == before["median_nmae"]
        corrections.append(
            {
                "path": str(path.relative_to(base)),
                "preserved_original": str(archive.relative_to(base)),
                "sha256_after": digest(path),
                "model_predictions_unchanged": arm != "seasonal_naive",
            }
        )
    if corrections:
        receipt = {
            "reason": (
                "All cells share the timestamp-based 168-hour comparator and training MASE "
                "denominator; legacy model inputs retain row-shifted lags"
            ),
            "corrections": corrections,
        }
        encoded = json.dumps(receipt, indent=2)
        receipt_path = (
            base
            / "reference_corrections"
            / (hashlib.sha256(encoded.encode()).hexdigest() + ".json")
        )
        receipt_path.write_text(encoded)
    print(json.dumps({"corrected_artifacts": len(corrections), "model_fits_changed": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "outputs/leakage")
    finalize(parser.parse_args().base)
