"""Reuse completed jobs only after exact common-cohort and source verification."""

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from safegrid.config.forecast_task import load_feature_tier

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def reuse(source, destination):
    old_manifest = source / "cohort/manifest.json"
    new_manifest = destination / "cohort/manifest.json"
    old = json.loads(old_manifest.read_text())
    new = json.loads(new_manifest.read_text())
    shared = old["sources"].keys() & new["sources"].keys()
    if not shared or any(old["sources"][key] != new["sources"][key] for key in shared):
        raise ValueError("The captured training code, data or budget changed")
    if old["sources"].keys() - new["sources"].keys():
        raise ValueError("The destination omits a captured source")
    proofs, copied = {}, []
    for cell in old["rows"]:
        left = pd.read_parquet(source / "cohort" / f"{cell}.parquet")
        right = pd.read_parquet(destination / "cohort" / f"{cell}.parquet")
        tier = load_feature_tier(cell)
        columns = list(
            dict.fromkeys(
                [
                    "ba_id",
                    "timestamp",
                    "forecast_origin_utc",
                    "split",
                    "demand",
                    "demand_forecast",
                    "demand_lag_168",
                    tier.residual_base,
                    *tier.allowed_columns,
                ]
            )
        )
        pd.testing.assert_frame_equal(left[columns], right[columns], check_exact=True)
        proofs[cell] = {
            "rows": len(left),
            "columns": columns,
            "relevant_rows_sha256": hashlib.sha256(
                pd.util.hash_pandas_object(left[columns], index=False).to_numpy().tobytes()
            ).hexdigest(),
        }
        for arm in (source / cell).iterdir():
            if not arm.is_dir():
                continue
            for seed in arm.glob("seed*"):
                metrics = seed / "metrics_per_ba.json"
                predictions = seed / "predictions.parquet"
                if not metrics.is_file() or not predictions.is_file():
                    continue
                payload = json.loads(metrics.read_text())
                frame = pd.read_parquet(predictions)
                expected = right.loc[right.split == "val", ["ba_id", "timestamp"]]
                expected = expected.rename(columns={"timestamp": "target_utc"}).reset_index(
                    drop=True
                )
                pd.testing.assert_frame_equal(
                    frame[["ba_id", "target_utc"]], expected, check_exact=True
                )
                if len(payload["per_ba"]) != 20:
                    raise ValueError("Cannot reuse an incomplete BA result")
                paths = [metrics, predictions]
                settings = arm / "selected_settings.json"
                if settings.is_file():
                    json.loads(settings.read_text())
                    paths.append(settings)
                for path in paths:
                    target = destination / path.relative_to(source)
                    source_hash = digest(path)
                    if target.exists():
                        if digest(target) != source_hash:
                            raise FileExistsError(f"Different existing prediction: {target}")
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
                    copied.append(
                        {"path": str(target.relative_to(destination)), "sha256": source_hash}
                    )
    receipt = {
        "source_manifest_sha256": digest(old_manifest),
        "destination_manifest_sha256": digest(new_manifest),
        "matched_captured_sources": sorted(shared),
        "exact_cell_proofs": proofs,
        "copied_files": copied,
    }
    folder = destination / "reuse_receipts"
    folder.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    (folder / f"{timestamp}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"exact_cells": list(proofs), "copied_files": len(copied)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/leakage_provisional")
    parser.add_argument("--destination", type=Path, default=ROOT / "outputs/leakage")
    args = parser.parse_args()
    reuse(args.source, args.destination)
