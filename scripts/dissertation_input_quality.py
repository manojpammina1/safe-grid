"""Trace extreme registered demand records without editing the benchmark.

The post-hoc 3x train-Q99.5 screen flags audit candidates, not attack labels or
a validated physical operating envelope. Only 2022-2024 source ZIPs are read.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from safegrid.pilot.dissertation_controls import bootstrap
from safegrid.pilot.research_inputs import check_exploratory_calendar

OUT = ROOT / "outputs/dissertation_pre_meeting_v1"


def quality_sensitivity():
    """Post-hoc diagnostics; affected BAs are selected by input flags, not scores."""
    destination = OUT / "input_quality_sensitivity.csv"
    if destination.exists():
        return
    candidates = pd.read_csv(OUT / "input_quality_candidates.csv")
    affected = set(candidates.ba_id)
    normalizers = pd.read_csv(OUT / "input_quality_normalizer_sensitivity.csv").set_index("ba_id")
    ratio = normalizers.original_mean_mw / normalizers.screened_mean_mw
    records = []

    def add(label, cell, pivot, left, right, allow_denominator=True):
        for view in ["all_bas_original", "screen_negative_bas"] + (
            ["all_bas_denominator_only_screen"] if allow_denominator else []
        ):
            selected = (
                pivot
                if view != "screen_negative_bas"
                else pivot[~pivot.index.get_level_values("ba_id").isin(affected)]
            )
            delta = selected[left] - selected[right]
            if label == "scheduling_cost_pct":
                delta = 100 * delta / selected[right]
            elif view == "all_bas_denominator_only_screen":
                delta *= selected.index.get_level_values("ba_id").map(ratio).to_numpy()
            days = selected.index.get_level_values("local_day")
            if label == "scheduling_cost_pct":
                days = pd.to_datetime(days).strftime("%Y-%m-01")
            interval = bootstrap(
                delta.to_numpy(), days, 1 if label == "scheduling_cost_pct" else 10
            )
            if interval["blocks"] != 6:
                raise ValueError("Quality sensitivity must preserve six seasonal clusters")
            records.append(
                {
                    "family": label,
                    "cell": cell,
                    "contrast": f"{left} minus {right}",
                    "view": view,
                    "bas": selected.index.get_level_values("ba_id").nunique(),
                    "ba_days": len(selected),
                    **interval,
                }
            )

    daily = pd.read_parquet(OUT / "policy_daily.parquet")
    for scenario, g in daily.groupby("scenario"):
        p = g.pivot(index=["ba_id", "local_day"], columns="policy", values="loss_pct")
        add("primary_proxy_pp", scenario, p, "coupled_gate", "equal_information_selector")
    newer = pd.read_parquet(OUT / "newer_run_daily.parquet")
    for (model, calibration), g in newer.groupby(["model", "calibration"]):
        p = g.pivot(index=["ba_id", "local_day"], columns="arm", values="loss_pct")
        add("newer_proxy_pp", model + "/" + calibration, p, "newer00_neg2", "newer00")
    neural = pd.read_parquet(OUT / "gpu_neural_daily.parquet")
    for model, g in neural.groupby("model"):
        p = g.pivot(index=["ba_id", "local_day"], columns="arm", values="loss_pct")
        add("neural_proxy_pp", model, p, "newer00_neg2", "newer00")
    uc = pd.read_parquet(OUT / "uc_daily_refined.parquet")
    for scenario, g in uc.groupby("scenario"):
        p = g.pivot(index=["ba_id", "local_day"], columns="policy", values="realized_objective")
        add("scheduling_cost_pct", scenario, p, "coupled_gate", "equal_information_selector", False)
    pd.DataFrame(records).to_csv(destination, index=False)


def source_rows(job):
    path, keys = job
    fields = [
        "Balancing Authority",
        "UTC Time at End of Hour",
        "Demand (MW)",
        "Demand (MW) (Adjusted)",
        "Demand (MW) (Imputed)",
    ]
    records = []
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.endswith("-balance.csv"))
        with archive.open(member) as handle:
            for chunk in pd.read_csv(handle, usecols=fields, chunksize=100000, low_memory=False):
                chunk = chunk[chunk["Balancing Authority"].isin({k[0] for k in keys})].copy()
                chunk["timestamp"] = pd.to_datetime(
                    chunk["UTC Time at End of Hour"],
                    format="%m/%d/%Y %I:%M:%S %p",
                    utc=True,
                    errors="raise",
                ) - pd.Timedelta(hours=1)
                for _, row in chunk.iterrows():
                    key = row["Balancing Authority"], row.timestamp
                    if key in keys:
                        records.append(
                            {
                                "ba_id": key[0],
                                "timestamp": key[1].isoformat(),
                                "source_zip": str(path.relative_to(ROOT)).replace("\\", "/"),
                                "source_member": member,
                                "raw_utc_label": row[fields[1]],
                                "raw_demand_mw": row[fields[2]],
                                "adjusted_demand_mw": row[fields[3]],
                                "imputed_demand_mw": row[fields[4]],
                            }
                        )
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return records, {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": digest}


def main():
    if (OUT / "input_quality_audit.json").exists():
        print("Input-quality audit exists; preserved")
        quality_sensitivity()
        return
    cohort = pd.read_parquet(ROOT / "outputs/leakage/cohort/dfout_wfcst.parquet")
    if not set(cohort.split).issubset({"train", "val"}):
        raise PermissionError("This audit may open train/validation cohorts only")
    quantiles = cohort[cohort.split.eq("train")].groupby("ba_id").demand.quantile(0.995)
    threshold = 3 * cohort.ba_id.map(quantiles)
    candidates = cohort[cohort.demand.gt(threshold)].copy()
    candidates["train_q995_mw"] = candidates.ba_id.map(quantiles)
    candidates[["ba_id", "timestamp", "split", "demand", "train_q995_mw"]].to_csv(
        OUT / "input_quality_candidates.csv", index=False
    )
    keys = set(zip(candidates.ba_id, pd.to_datetime(candidates.timestamp, utc=True), strict=True))
    folder = ROOT / "data/raw/eia930/zenodo-23856424"
    paths = [
        folder / f"eia930-{year}half{half}.zip" for year in [2022, 2023, 2024] for half in [1, 2]
    ]
    records, sources = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for rows, source in pool.map(source_rows, [(p, keys) for p in paths]):
            records.extend(rows)
            sources.append(source)
    pd.DataFrame(records).to_csv(OUT / "input_quality_raw_source_rows.csv", index=False)
    source_values = {
        (r["ba_id"], pd.Timestamp(r["timestamp"])): r["raw_demand_mw"] for r in records
    }
    matching_values = sum(
        source_values.get((r.ba_id, pd.Timestamp(r.timestamp))) == r.demand
        for r in candidates.itertuples()
    )
    sensitivity = []
    for ba, group in cohort[cohort.split.eq("val")].groupby("ba_id"):
        good = group.demand.le(3 * quantiles[ba])
        full, screened = group.demand.mean(), group.loc[good, "demand"].mean()
        sensitivity.append(
            {
                "ba_id": ba,
                "val_rows": len(group),
                "candidate_rows": int((~good).sum()),
                "original_mean_mw": full,
                "screened_mean_mw": screened,
                "original_vs_screened_mean_inflation_pct": (full / screened - 1) * 100,
            }
        )
    pd.DataFrame(sensitivity).to_csv(OUT / "input_quality_normalizer_sensitivity.csv", index=False)
    flags = []
    for name in ["prepared.parquet", "matched_hourly_inputs.parquet"]:
        check_exploratory_calendar(OUT / name)
        frame = pd.read_parquet(OUT / name)
        for split, group in frame.groupby("study_split"):
            flagged = np.zeros(len(group), dtype=bool)
            for column in ["demand", "demand_lag_24", "demand_lag_48", "demand_lag_168"]:
                flagged |= group[column].gt(3 * group.ba_id.map(quantiles)).to_numpy()
            flags.append(
                {
                    "file": name,
                    "split": split,
                    "rows": len(group),
                    "rows_with_any_screen_flag": int(flagged.sum()),
                }
            )
    report = {
        "status": "post-hoc diagnostic; no data edits, replacement labels or retraining",
        "screen": (
            "demand above 3 x BA train-only Q99.5; heuristic audit candidates, "
            "not proven invalidity"
        ),
        "candidate_target_rows": len(candidates),
        "by_split": candidates.split.value_counts().to_dict(),
        "raw_source_matches": len(records),
        "raw_values_matching_frozen_cohort": int(matching_values),
        "source_time_convention": "EIA UTC end-of-hour minus one hour = cohort interval start",
        "source_archives_2022_2024": sources,
        "selected_date_flags": flags,
        "consequence": (
            "Frozen predictors inherit source-data anomalies. Clean-data generalization "
            "and publication readiness require a versioned quality policy and reruns; "
            "this audit does not clear those claims."
        ),
    }
    (OUT / "input_quality_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    quality_sensitivity()


if __name__ == "__main__":
    main()
