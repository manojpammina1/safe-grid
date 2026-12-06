"""Test a newer full-horizon HRRR cycle before the midnight reporting cutoff.

The original 12Z(D-1) arm is protocol-defined, not claimed operationally newest.
Use archive headers only as retrospective feasibility evidence, never receipts.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import joblib
import numpy as np
import pandas as pd

from safegrid.data.hrrr import station_locations
from safegrid.evaluation.frozen_models import predict_frozen
from safegrid.pilot.dissertation_controls import weather_predict
from scripts.dissertation_pre_meeting import OUT, fetch_one, save_json


def main():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    from safegrid.pilot.research_inputs import check_exploratory_calendar

    check_exploratory_calendar(OUT / "prepared.parquet")
    if (OUT / "newer_run_summary.csv").exists() and (
        OUT / "newer_run_raw_predictions.parquet"
    ).exists():
        print("Newer-run control exists; preserved")
        return
    frame = pd.read_parquet(OUT / "prepared.parquet")
    dates = sorted(frame.local_day.unique())
    design = {
        "status": (
            "additional exploratory check after initial inspection; no test-based model selection"
        ),
        "product": "HRRR 00Z on the target UTC date",
        "leads": list(range(4, 32)),
        "purpose": (
            "Check whether protocol-defined 12Z(D-1) is operationally newest before midnight"
        ),
        "availability_rule": (
            "Used field archive LastModified <= BA deadline; historical receiver receipt UNKNOWN"
        ),
        "calibration_modes": ["shared_original_2024_offset", "own_source_matched_2024_windows"],
        "model_families": ["original_median", "direct_quantile_5over6"],
        "limitations": (
            "Models were trained with HRRR12 inputs, not retrained on a new-source archive"
        ),
    }
    save_json(OUT / "newer_run_design.json", design)
    locations = station_locations(ROOT, sorted(frame.ba_id.unique()))
    tasks = [(pd.Timestamp(day).strftime("%Y%m%d"), lead) for day in dates for lead in range(4, 32)]
    errors = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {
            pool.submit(fetch_one, "hrrr00target", day, lead, locations): (day, lead)
            for day, lead in tasks
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:
                errors.append({"task": futures[future], "error": str(exc)})
            if i % 100 == 0 or i == len(tasks):
                print("Newer-run fields", i, "/", len(tasks), "errors", len(errors), flush=True)
    save_json(OUT / "newer_run_fetch_errors.json", errors)
    if errors:
        raise RuntimeError("Newer-run archive requests failed; resume cache before scoring")
    frames, availability = [], []
    for day, group in frame.groupby("local_day", sort=True):
        key = pd.Timestamp(day).strftime("%Y%m%d")
        fields = [
            json.loads(p.read_text())
            for p in sorted((OUT / "weather/hrrr00target").glob(key + "_*.json"))
        ]
        points = pd.DataFrame(
            [
                {
                    "ba_id": ba,
                    "timestamp": pd.Timestamp(f["valid_time_utc"]),
                    "temp_new": v,
                    "archive_modified": pd.Timestamp(f["last_modified_utc"]),
                }
                for f in fields
                for ba, v in f["points_f"].items()
            ]
        )
        g = group.merge(points, on=["ba_id", "timestamp"], validate="one_to_one")
        g["archive_eligible"] = g.archive_modified.le(g.forecast_origin_utc)
        for ba, part in g.groupby("ba_id"):
            availability.append(
                {
                    "ba_id": ba,
                    "local_day": day,
                    "hours": len(part),
                    "all_archive_headers_before_deadline": bool(part.archive_eligible.all()),
                    "minimum_margin_hours": float(
                        (
                            (part.forecast_origin_utc - part.archive_modified).dt.total_seconds()
                            / 3600
                        ).min()
                    ),
                    "historical_receiver_receipt": "UNKNOWN",
                }
            )
        frames.append(g)
    frame = pd.concat(frames, ignore_index=True)
    pd.DataFrame(availability).to_csv(OUT / "newer_run_availability.csv", index=False)
    good = frame.groupby(["ba_id", "local_day"]).archive_eligible.transform("all")
    frame = frame[good].reset_index(drop=True)
    if not len(frame):
        raise RuntimeError("No archive-eligible newer-run origins")
    frame[
        [
            "ba_id",
            "local_day",
            "timestamp",
            "forecast_origin_utc",
            "temp_new",
            "archive_modified",
            "archive_eligible",
            "study_split",
            "demand",
        ]
    ].to_parquet(OUT / "newer_run_input_temperatures.parquet", index=False)
    original = joblib.load(
        ROOT / "outputs/frozen_models/main/dfout_wfcst/local_lgbm/seed0/model.joblib"
    )
    no_weather = joblib.load(
        ROOT / "outputs/frozen_models/main/dfout_wnone/local_lgbm/seed0/model.joblib"
    )
    quantile = {
        **original,
        "models": {
            ba: joblib.load(OUT / "direct_quantile_models/weather" / f"{ba}.joblib")
            for ba in original["models"]
        },
    }
    qnone = {
        **no_weather,
        "models": {
            ba: joblib.load(OUT / "direct_quantile_models/none" / f"{ba}.joblib")
            for ba in original["models"]
        },
    }
    cal = json.loads((OUT / "calibration.json").read_text())
    peak = frame.local_timestamp.dt.hour.between(12, 20)
    all_rows, hourly_records, offset_records = [], [], {}
    training_records = json.loads((OUT / "direct_quantile_training.json").read_text())
    for label, weather, none in [
        ("original_median", original, no_weather),
        ("direct_quantile_5over6", quantile, qnone),
    ]:
        predictions = {
            "nominal12": weather_predict(weather, frame, frame.temp_clean),
            "newer00": weather_predict(weather, frame, frame.temp_new),
            "newer00_neg2": weather_predict(weather, frame, frame.temp_new - peak * 3.6),
            "newer00_pos2": weather_predict(weather, frame, frame.temp_new + peak * 3.6),
            "none": predict_frozen(none, frame),
        }
        hourly = frame[["ba_id", "local_day", "timestamp", "study_split", "demand"]].copy()
        hourly["model"] = label
        for arm, values in predictions.items():
            hourly[arm] = values
        hourly_records.append(hourly)
        development = frame.study_split.eq("development")
        offsets = {
            arm: (frame.loc[development, "demand"] - predictions[arm][development])
            .groupby(frame.loc[development, "ba_id"])
            .quantile(5 / 6)
            .to_dict()
            for arm in ["nominal12", "newer00", "none"]
        }
        shared = (
            cal
            if label == "original_median"
            else {
                cell: {
                    r["ba_id"]: r["offsets"]["5"]
                    for r in training_records
                    if r["cell"] == cell and abs(r["tau"] - 5 / 6) < 1e-12
                }
                for cell in ["weather", "none"]
            }
        )
        offset_records[label] = {
            "own_source_matched_2024_windows": offsets,
            "shared_original_2024_offset": {k: shared[k] for k in ["weather", "none"]},
        }
        for mode in design["calibration_modes"]:
            for arm, raw in predictions.items():
                source = (
                    "none"
                    if arm == "none"
                    else "newer00"
                    if arm.startswith("newer00")
                    else "nominal12"
                )
                offset = (
                    shared["none" if arm == "none" else "weather"]
                    if mode == "shared_original_2024_offset"
                    else offsets[source]
                )
                prediction = raw + frame.ba_id.map(offset).to_numpy()
                for (ba, day), group in frame[~development].groupby(
                    ["ba_id", "local_day"], sort=True
                ):
                    ix = group.index.to_numpy()
                    y = group.demand.to_numpy()
                    pred = prediction[ix]
                    error = y - pred
                    all_rows.append(
                        {
                            "model": label,
                            "calibration": mode,
                            "arm": arm,
                            "ba_id": ba,
                            "local_day": day,
                            "loss_pct": float(
                                (np.maximum(-error, 0) + 5 * np.maximum(error, 0)).sum()
                                / cal["daily_load_2024"][ba]
                                * 100
                            ),
                            "coverage_pct": float((y <= pred).mean() * 100),
                            "sf5": int((error > 0.05 * y.max()).sum()),
                        }
                    )
    result = pd.DataFrame(all_rows)
    if (OUT / "newer_run_daily.parquet").exists():
        pd.testing.assert_frame_equal(result, pd.read_parquet(OUT / "newer_run_daily.parquet"))
    else:
        result.to_parquet(OUT / "newer_run_daily.parquet", index=False)
    pd.concat(hourly_records, ignore_index=True).to_parquet(
        OUT / "newer_run_raw_predictions.parquet", index=False
    )
    save_json(OUT / "newer_run_offsets.json", offset_records)
    result.groupby(["model", "calibration", "arm"]).agg(
        days=("loss_pct", "size"),
        mean_loss_pct=("loss_pct", "mean"),
        coverage_pct=("coverage_pct", "mean"),
        sf5_per100days=("sf5", lambda x: x.mean() * 100),
    ).to_csv(OUT / "newer_run_summary.csv")
    print("Newer-run controls complete", len(result), "records", flush=True)


if __name__ == "__main__":
    main()
