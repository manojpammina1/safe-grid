"""Recompute every released baseline table without the research repository."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import reproduce_analyses
from .scorer import Benchmark

METRICS = ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h", "n"]


def compare_metrics(actual, expected, keys):
    left = actual.set_index(keys).sort_index()
    right = expected.set_index(keys).sort_index()
    if not left.index.equals(right.index):
        raise ValueError("Reproduced baseline coverage differs from the published table")
    a = left[METRICS].to_numpy(dtype=float)
    b = right[METRICS].to_numpy(dtype=float)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)
    difference = np.abs(a - b)
    finite = difference[np.isfinite(difference)]
    return float(finite.max()) if len(finite) else None


def verify_checksums(benchmark):
    count = 0
    for line in (benchmark.root / "CHECKSUMS.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        with benchmark.path(name).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Release checksum mismatch: {name}")
        count += 1
    return count


def reproduce(root):
    benchmark = Benchmark(root)
    count = verify_checksums(benchmark)
    registry = json.loads((benchmark.root / "baselines/registry.json").read_text())
    records, full, cold = [], {}, {}
    for entry in registry:
        predictions = pd.read_parquet(benchmark.path(entry["path"]))
        if entry["task"] == "cold":
            detailed, actual, summary = benchmark.cold_start(predictions, entry["split"])
            expected_folds = pd.read_csv(benchmark.path(entry["fold_metrics"]))
            fold_error = compare_metrics(
                detailed, expected_folds, ["ba_id", "k", "onboarding", "seed"]
            )
            keys = ["ba_id", "k"]
            cold.setdefault(entry["split"], []).append(detailed.assign(arm=entry["arm"]))
        else:
            detailed, actual, summary = benchmark.full_history(
                predictions, entry["split"], entry["cohort"], False, entry["cell"]
            )
            if entry["cohort"] == "common":
                for screen, screened in [("all", detailed), ("quality_screened", None)]:
                    if screened is None:
                        screened, _, _ = benchmark.full_history(
                            predictions, entry["split"], entry["cohort"], True, entry["cell"]
                        )
                    full.setdefault(entry["split"], []).append(
                        screened.assign(
                            cell=entry["cell"],
                            arm=entry["arm"],
                            screen=screen,
                        )
                    )
            fold_error = None
            keys = ["ba_id"]
        expected = pd.read_csv(benchmark.path(entry["expected"]))
        error = compare_metrics(actual, expected, keys)
        records.append(
            {
                "path": entry["path"],
                "per_ba_rows": len(actual),
                "max_abs_metric_difference": error,
                "max_abs_cold_fold_difference": fold_error,
                "summary": summary,
            }
        )
        print(
            json.dumps({"completed": len(records), "total": len(registry), "path": entry["path"]}),
            flush=True,
        )
    analyses = reproduce_analyses(benchmark, full, cold)
    return {
        "status": "passed",
        "scope": (
            "All released per-BA baseline/cold-fold metrics and main leakage, paired cold-start "
            "and registered holdout hypothesis tables; no model fitting. Budget/provenance "
            "tables are checksum-verified metadata, not remeasured training or network traffic."
        ),
        "checksum_files_verified": count,
        "baseline_entries": len(records),
        "relative_tolerance": 1e-12,
        "absolute_tolerance": 1e-12,
        "entries": records,
        "analysis_tables": analyses,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = reproduce(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps({"status": result["status"], "baseline_entries": result["baseline_entries"]}),
        flush=True,
    )
