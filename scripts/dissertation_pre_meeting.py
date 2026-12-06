"""Reproducible, non-destructive exploratory controls for the advisor meeting.

Run phases separately; all new artifacts live outside results/. Historical
2025/26 targets are exposed exploratory data, never a dissertation holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/dissertation_pre_meeting_v1"
CFG = json.loads((ROOT / "configs/dissertation_pre_meeting_v1.json").read_text())

import numpy as np
import pandas as pd
import requests

from safegrid.data.hrrr import decode_points, request_field, station_locations, temperature_range
from safegrid.evaluation.frozen_models import predict_frozen
from safegrid.features.weather import hdh_cdh


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def pilot_modules(folder):
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    sys.path.insert(0, str(folder))

    def load(name):
        spec = importlib.util.spec_from_file_location(name, folder / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load("run_gate_zero_pilot"), load("run_gate_zero_calibrated")


def weather_frame(frame, temp):
    out = frame.copy()
    out["temp_fcst_f"] = np.asarray(temp)
    out["hdh_fcst"], out["cdh_fcst"] = hdh_cdh(out.temp_fcst_f)
    return out


def prepare(folder):
    if (OUT / "prepared.parquet").exists():
        print("Prepared data already exist; preserved", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot = OUT / "results_preservation_before.json"
    if not snapshot.exists():
        protected = json.loads(
            (ROOT / "paper/submission_applied_energy/protected_evidence_snapshot.json").read_text()
        )
        for name, expected in protected["results"].items():
            if sha(ROOT / name) != expected:
                raise ValueError(f"Protected result mismatch before controls: {name}")
        save_json(
            snapshot,
            {
                str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
                for p in sorted((ROOT / "results").rglob("*"))
                if p.is_file()
            },
        )
    if not (OUT / "config_at_run_start.json").exists():
        (OUT / "config_at_run_start.json").write_bytes(
            (ROOT / "configs/dissertation_pre_meeting_v1.json").read_bytes()
        )
    import shutil

    reference = ROOT / "benchmark/pglib_uc_reference"
    for path in reference.rglob("*"):
        if path.is_file():
            dest = OUT / "uc_source" / path.relative_to(reference)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(path, dest)
    pilot, calibration = pilot_modules(folder)
    pilot.SAFEGRID_ROOT = ROOT
    pilot.PILOT_DIR = folder
    pilot.CACHE_DIR = folder / "hrrr_cache"
    calibration.SAFEGRID_ROOT = ROOT
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": sha(ROOT / "configs/dissertation_pre_meeting_v1.json"),
        "source_folder": str(folder),
        "sources": {},
    }
    for p in sorted(folder.glob("*.py")):
        manifest["sources"][p.name] = sha(p)
        dest = OUT / "original_pilot_source" / p.name
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            dest.write_bytes(p.read_bytes())
    aw, an = calibration.audit_artifact("dfout_wfcst"), calibration.audit_artifact("dfout_wnone")
    manifest["models"] = {
        k: {x: v for x, v in a.items() if x != "artifact"}
        for k, a in [("weather", aw), ("none", an)]
    }
    print("Computing original 2024 calibration", flush=True)
    ow, on, loads, date_range = calibration.compute_2024_val_calibration(
        aw["artifact"], an["artifact"]
    )
    save_json(
        OUT / "calibration.json",
        {"weather": ow, "none": on, "daily_load_2024": loads, "date_range": date_range},
    )
    print("Loading original sample", flush=True)
    from omegaconf import OmegaConf

    data_cfg = OmegaConf.load(ROOT / "configs/data/eia930_v5.yaml")
    raw = pilot.load_demand_and_base_features(
        list(data_cfg.bas), int(data_cfg.demand_publication_lag_hours)
    )
    raw = pilot.load_hrrr_weather(raw)
    counts_before = raw.groupby(["ba_id", "local_day"]).size()
    raw = raw.dropna(subset=["demand", "demand_lag_168"]).reset_index(drop=True)
    for col in ("demand_lag_24", "demand_lag_48"):
        raw[col] = raw[col].fillna(raw.demand_lag_168)
    raw = raw[raw.groupby(["ba_id", "local_day"]).demand.transform("count") == 24].copy()
    raw["study_split"] = "exposed_exploratory"
    records = []
    for (ba, day), count in counts_before.items():
        retained = len(raw[(raw.ba_id == ba) & (raw.local_day == day)])
        records.append(
            {
                "ba_id": ba,
                "local_day": day,
                "calendar_rows": int(count),
                "retained_rows": retained,
                "reason": "included"
                if retained == 24
                else "nonpositive_or_missing_actual_or_weekly_lag",
            }
        )
    save_json(OUT / "sample_manifest.json", records)
    print("Loading 2024 policy development windows", flush=True)
    dev = pd.read_parquet(ROOT / "outputs/leakage/cohort/dfout_wfcst.parquet")
    dev = dev[
        (dev.split == "val")
        & dev.local_timestamp.dt.month.isin(CFG["development_months"])
        & dev.local_timestamp.dt.day.between(*CFG["development_days"])
    ].copy()
    dev["local_day"] = dev.local_timestamp.dt.strftime("%Y-%m-%d")
    dev["temp_clean"] = dev.temp_fcst_f
    dev["temp_stale_6h"] = np.nan
    dev["temp_stale_12h"] = np.nan
    dev["n_ffill_6h"] = 0
    dev["n_ffill_12h"] = 0
    dev["study_split"] = "development"
    dev = dev[dev.groupby(["ba_id", "local_day"]).demand.transform("count") == 24].copy()
    frame = (
        pd.concat([dev, raw], ignore_index=True)
        .sort_values(["ba_id", "timestamp"])
        .reset_index(drop=True)
    )
    frame.to_parquet(OUT / "prepared.parquet", index=False)
    save_json(OUT / "input_manifest.json", manifest)
    print("Prepared", len(frame), "hours; original", len(raw), "development", len(dev), flush=True)
    # Reproduce all reported scenarios before changing their support.
    peak = raw.local_timestamp.dt.hour.between(12, 20)
    scenarios = {
        "F_clean": raw.temp_clean,
        "F_stale_6h": raw.temp_stale_6h,
        "F_stale_12h": raw.temp_stale_12h,
        "F_signed_bias_pos2": raw.temp_clean + peak * 3.6,
        "F_signed_bias_neg2": raw.temp_clean - peak * 3.6,
    }
    for name, temp in scenarios.items():
        raw[f"yhat_{name}_uncal"] = predict_frozen(aw["artifact"], weather_frame(raw, temp))
        raw[f"yhat_{name}_cal"] = raw[f"yhat_{name}_uncal"] + raw.ba_id.map(ow)
    raw["yhat_F_no_weather_uncal"] = predict_frozen(an["artifact"], raw)
    raw["yhat_F_no_weather_cal"] = raw.yhat_F_no_weather_uncal + raw.ba_id.map(on)
    raw.to_parquet(OUT / "replication_hourly.parquet", index=False)
    _, daily = calibration.evaluate_suite(raw, list(scenarios) + ["F_no_weather"], loads, "_cal")
    daily.to_parquet(OUT / "replication_daily.parquet", index=False)
    summary = daily.groupby("scenario").agg(
        days=("loss", "size"),
        mean_delta_pct=("delta_loss_load_pct", "mean"),
        mean_delta_weighted_mwh=("delta_loss_mwh", "mean"),
        extra_sf5=("extra_sf5", "mean"),
    )
    summary["extra_sf5"] *= 100
    summary.to_csv(OUT / "replication_summary.csv")
    print(summary.to_string(), flush=True)


_LOCK = threading.Lock()
_GRIDS = {}


def fetch_one(product, day, lead, locations):
    cache = OUT / "weather" / product
    cache.mkdir(parents=True, exist_ok=True)
    stem = f"{day}_{lead:03}"
    dest = cache / (stem + ".json")
    if dest.exists():
        return json.loads(dest.read_text())
    start = time.time()
    if product in ("hrrr06", "hrrr00target"):
        content, meta = request_field(day, 6 if product == "hrrr06" else 0, lead)
    else:
        key = f"gfs.{day}/12/atmos/gfs.t12z.pgrb2.0p25.f{lead:03}"
        url = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/" + key
        for attempt in range(3):
            try:
                idx = requests.get(url + ".idx", timeout=45)
                idx.raise_for_status()
                first, last = temperature_range(idx.text)
                response = requests.get(url, headers={"Range": f"bytes={first}-{last}"}, timeout=90)
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != last - first + 1:
                    raise ValueError("Incomplete ranged GFS field")
                content = response.content
                meta = {
                    "key": key,
                    "last_modified_utc": response.headers.get("Last-Modified"),
                    "first_byte": first,
                    "last_byte": last,
                    "bytes": len(content),
                    "url": url,
                }
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    with _LOCK:
        points, grid = decode_points(content, locations, _GRIDS.get(product))
        if product not in _GRIDS:
            _GRIDS[product] = grid
            save_json(cache / "grid.json", grid)
    cycle = {"hrrr06": 6, "hrrr00target": 0, "gfs12": 12}[product]
    issued = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=cycle)
    meta.update(
        product=product,
        origin_day=day,
        lead=lead,
        issue_time_utc=issued.isoformat(),
        valid_time_utc=(issued + pd.Timedelta(hours=lead)).isoformat(),
        points_f=points,
        field_sha256=hashlib.sha256(content).hexdigest(),
        retrieved_utc=datetime.now(timezone.utc).isoformat(),
        receipt_status="current_archive_retrieval_NOT_historical_receiver_receipt",
        seconds=time.time() - start,
    )
    save_json(dest, meta)
    return meta


def fetch_weather(workers):
    frame = pd.read_parquet(OUT / "prepared.parquet", columns=["ba_id", "local_day", "study_split"])
    locations = station_locations(ROOT, sorted(frame.ba_id.unique()))
    save_json(OUT / "weather/locations.json", locations)
    dates = sorted(frame.local_day.unique())
    tasks = [
        ("gfs12", (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y%m%d"), lead)
        for day in dates
        for lead in CFG["gfs_leads"]
    ]
    tasks += [
        ("hrrr06", (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y%m%d"), lead)
        for day in dates
        if day.startswith("2024")
        for lead in range(22, 49)
    ]
    errors = []
    print("Weather fields", len(tasks), "workers", workers, flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_one, product, day, lead, locations): (product, day, lead)
            for product, day, lead in tasks
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:
                errors.append({"task": futures[future], "error": str(exc)})
            if i % 50 == 0 or i == len(tasks):
                print("Weather", i, "/", len(tasks), "errors", len(errors), flush=True)
    save_json(OUT / "weather/fetch_errors.json", errors)
    if errors:
        raise RuntimeError(f"{len(errors)} weather requests failed; rerun resumes cache")


def main():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices=["prepare", "fetch", "policies", "warmstart", "uc", "report"]
    )
    parser.add_argument(
        "--pilot-folder", type=Path, default=Path(r"C:\Users\manoj\Desktop\PhD\gate_zero_pilot")
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    from safegrid.pilot.research_inputs import check_exploratory_calendar, verify_research_inputs

    checked = verify_research_inputs(ROOT)
    save_json(OUT / "verified_frozen_inputs.json", checked)
    for name in ["prepared.parquet", "matched_hourly_inputs.parquet", "action_bank_index.parquet"]:
        if (OUT / name).exists():
            check_exploratory_calendar(OUT / name)
    if args.phase == "prepare":
        prepare(args.pilot_folder)
    elif args.phase == "fetch":
        fetch_weather(args.workers)
    elif args.phase == "warmstart":
        from safegrid.pilot.scheduling_control import build_reference_start

        build_reference_start(OUT / "uc_source", CFG["uc"])
    else:
        from safegrid.pilot.dissertation_controls import run_phase

        run_phase(args.phase, ROOT, OUT, CFG, args.workers)


if __name__ == "__main__":
    main()
