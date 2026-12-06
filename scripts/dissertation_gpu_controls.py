"""GPU replay and frozen neural architecture controls on exposed dates only.

Added after the primary comparison at the user's GPU request. No model fitting,
policy retuning, new evaluation dates or new novelty claim is performed here.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
import torch

from safegrid.evaluation.frozen_models import predict_frozen
from safegrid.features.weather import hdh_cdh
from safegrid.pilot.dissertation_controls import bootstrap
from safegrid.pilot.gpu_control import batched_neural_predict
from safegrid.pilot.research_inputs import check_exploratory_calendar, require_sha256

OUT = ROOT / "outputs/dissertation_pre_meeting_v1"


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def replay_primary():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    meta = pd.read_parquet(OUT / "action_bank_index.parquet")
    include = meta.study_split.eq("exposed_exploratory").to_numpy()
    recorded = pd.read_parquet(OUT / "policy_daily.parquet")
    with np.load(OUT / "action_bank.npz") as data:
        banks = torch.tensor(data["banks"][include], device="cuda", dtype=torch.float64)
        actual = torch.tensor(data["actuals"][include], device="cuda", dtype=torch.float64)
        normalizer = torch.tensor(meta[include].normalizer.to_numpy(), device="cuda")
        policies = [k for k in data.files if k.startswith("policy_")]
        choices = torch.tensor(np.stack([data[k][include] for k in policies]), device="cuda")
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    pred = banks[torch.arange(len(banks), device="cuda")[None], choices]
    errors = actual[None] - pred
    loss = (torch.clamp(-errors, min=0) + 5 * torch.clamp(errors, min=0)).sum(-1)
    loss = (100 * loss / normalizer[None]).cpu().numpy()
    sf = (errors > 0.05 * actual.max(-1).values[None, :, None]).sum(-1).cpu().numpy()
    end.record()
    torch.cuda.synchronize()
    maximum, count = 0.0, 0
    for i, policy in enumerate(policies):
        computed = meta[include][["ba_id", "local_day", "scenario"]].copy()
        computed["computed"], computed["computed_sf"] = loss[i], sf[i]
        merged = recorded[recorded.policy.eq(policy[7:])].merge(
            computed, on=["ba_id", "local_day", "scenario"], validate="one_to_one"
        )
        delta = float(abs(merged.loss_pct - merged.computed).max())
        if (
            len(merged) != len(computed)
            or delta > 1e-10
            or not (merged.sf5 == merged.computed_sf).all()
        ):
            raise ValueError("GPU replay mismatch")
        count += len(merged)
        maximum = max(maximum, delta)
    return {
        "records_verified": count,
        "maximum_loss_difference": maximum,
        "cuda_seconds": start.elapsed_time(end) / 1000,
    }


def main():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    start = time.perf_counter()
    if (OUT / "gpu_neural_daily.parquet").exists():
        print("Completed GPU controls exist; preserved")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; do not silently substitute CPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    for name in [
        "prepared.parquet",
        "action_bank_index.parquet",
        "newer_run_input_temperatures.parquet",
    ]:
        check_exploratory_calendar(OUT / name)
    design = {
        "status": "additional exploratory architecture control after primary inspection",
        "trigger": "user requested use of the available GPU",
        "models": ["frozen local residual MLP seed0", "frozen centralized residual MLP seed0"],
        "training": "unchanged registered 2022/23 fits; saved 2024-selected checkpoints",
        "calibration": (
            "unaltered source-specific forecasts from the same 40 development dates "
            "in 2024; tau=5/6"
        ),
        "evaluation": "same closed original 1194 BA-days; no new dates",
        "arms": ["nominal12", "newer00", "newer00_neg2", "newer00_pos2", "none"],
        "policy_status": "no security gate retuned or evaluated on these neural action banks",
        "cpu_cuda_prediction_tolerance_mw": 0.1,
        "large_input_roundoff_guard": (
            "0.1 MW plus 8 float32 ULPs at max(abs(weekly baseline), abs(residual)); "
            "numerical diagnostic, not a formal error bound. Original absolute-only "
            "check failed at a 9,971,121 MW saved validation lag; data remain unchanged."
        ),
        "comparison_limits": (
            "MSE residual models plus 2024 offset; not direct quantile neural training "
            "or matched-capacity/budget comparison to LightGBM"
        ),
    }
    write("gpu_neural_design.json", design)
    gpu_replay = replay_primary()
    frame = pd.read_parquet(OUT / "prepared.parquet")
    temperatures = pd.read_parquet(OUT / "newer_run_input_temperatures.parquet")
    frame = frame.merge(
        temperatures[["ba_id", "timestamp", "temp_new"]],
        on=["ba_id", "timestamp"],
        validate="one_to_one",
    )
    calibration = json.loads((OUT / "calibration.json").read_text())
    models, records, hourly, offsets_all, timings = {}, [], [], {}, []
    for label in ["local", "centralized"]:
        predictions = {}
        for cell, family in [("dfout_wfcst", "weather"), ("dfout_wnone", "none")]:
            directory = ROOT / f"outputs/frozen_models/main/{cell}/{label}/seed0"
            receipt = json.loads((directory / "receipt.json").read_text())
            digest = require_sha256(directory / "model.joblib", receipt["model_sha256"])
            require_sha256(
                ROOT / f"outputs/leakage/cohort/{cell}.parquet", receipt["cohort_sha256"]
            )
            require_sha256(ROOT / "configs/prereg_b.yaml", receipt["prereg_sha256"])
            models[f"{cell}/{label}"] = {"sha256": digest, "budget": receipt["budget"]}
            artifact = joblib.load(directory / "model.joblib")
            cohort = pd.read_parquet(ROOT / f"outputs/leakage/cohort/{cell}.parquet")
            validation = cohort[cohort.split.eq("val")].reset_index(drop=True)
            cpu = predict_frozen(artifact, validation)
            gpu, timing = batched_neural_predict(artifact, validation)
            difference = float(np.max(abs(cpu - gpu)))
            base = validation[artifact["base"]].to_numpy(dtype=np.float32)
            magnitude = np.maximum.reduce([abs(base), abs(cpu - base), np.ones(len(base))])
            tolerance = 0.1 + 8 * np.spacing(magnitude.astype(np.float32))
            if (abs(cpu - gpu) > tolerance).any():
                raise ValueError("CPU/CUDA model prediction mismatch")
            timing.update(
                model=label,
                family=family,
                phase="full_2024_agreement",
                maximum_cpu_gpu_difference_mw=difference,
                rows_above_original_absolute_tolerance=int((abs(cpu - gpu) > 0.1).sum()),
                maximum_scale_aware_tolerance_mw=float(tolerance.max()),
            )
            timings.append(timing)
            variants = {"none": frame} if family == "none" else {}
            if family == "weather":
                peak = frame.local_timestamp.dt.hour.between(12, 20).to_numpy()
                for arm, temp in {
                    "nominal12": frame.temp_clean,
                    "newer00": frame.temp_new,
                    "newer00_neg2": frame.temp_new - peak * 3.6,
                    "newer00_pos2": frame.temp_new + peak * 3.6,
                }.items():
                    variant = frame.copy()
                    variant["temp_fcst_f"] = temp
                    variant["hdh_fcst"], variant["cdh_fcst"] = hdh_cdh(variant.temp_fcst_f)
                    variants[arm] = variant
            joined = pd.concat(variants.values(), ignore_index=True)
            gpu, timing = batched_neural_predict(artifact, joined)
            cpu = predict_frozen(artifact, joined)
            difference = float(np.max(abs(cpu - gpu)))
            if difference > 0.1:
                raise ValueError("Selected-date CPU/CUDA prediction mismatch")
            timing.update(model=label, family=family, phase="all_source_and_bias_arms")
            timing["maximum_cpu_gpu_difference_mw"] = difference
            timings.append(timing)
            for i, arm in enumerate(variants):
                predictions[arm] = gpu[i * len(frame) : (i + 1) * len(frame)].astype(float)
        development = frame.study_split.eq("development").to_numpy()
        offsets = {
            arm: (frame.loc[development, "demand"] - predictions[arm][development])
            .groupby(frame.loc[development, "ba_id"])
            .quantile(5 / 6)
            .to_dict()
            for arm in ["nominal12", "newer00", "none"]
        }
        offsets_all[label] = offsets
        h = frame[["ba_id", "local_day", "timestamp", "study_split", "demand"]].copy()
        h["model"] = label
        for arm, raw in predictions.items():
            source = "newer00" if arm.startswith("newer00") else arm
            prediction = raw + frame.ba_id.map(offsets[source]).to_numpy()
            h[arm] = prediction
            for (ba, day), g in frame[~development].groupby(["ba_id", "local_day"]):
                indices = g.index.to_numpy()
                y, p = g.demand.to_numpy(), prediction[indices]
                error = y - p
                records.append(
                    {
                        "model": label,
                        "arm": arm,
                        "ba_id": ba,
                        "local_day": day,
                        "loss_pct": float(
                            (np.maximum(-error, 0) + 5 * np.maximum(error, 0)).sum()
                            / calibration["daily_load_2024"][ba]
                            * 100
                        ),
                        "coverage_pct": float((y <= p).mean() * 100),
                        "sf5": int((error > 0.05 * y.max()).sum()),
                    }
                )
        hourly.append(h)
    daily = pd.DataFrame(records)
    daily.to_parquet(OUT / "gpu_neural_daily.parquet", index=False)
    pd.concat(hourly, ignore_index=True).to_parquet(OUT / "gpu_neural_hourly.parquet", index=False)
    summary = daily.groupby(["model", "arm"]).agg(
        days=("loss_pct", "size"),
        mean_loss_pct=("loss_pct", "mean"),
        coverage_pct=("coverage_pct", "mean"),
        sf5_per100days=("sf5", lambda x: x.mean() * 100),
    )
    summary.to_csv(OUT / "gpu_neural_summary.csv")
    effects = []
    for model, g in daily.groupby("model"):
        pivot = g.pivot(index=["ba_id", "local_day"], columns="arm", values="loss_pct")
        for arm in ["nominal12", "newer00_neg2", "newer00_pos2", "none"]:
            effects.append(
                {
                    "model": model,
                    "arm": arm,
                    **bootstrap(
                        (pivot[arm] - pivot.newer00).to_numpy(),
                        pivot.index.get_level_values("local_day"),
                        10,
                    ),
                }
            )
    pd.DataFrame(effects).to_csv(OUT / "gpu_neural_effects.csv", index=False)
    write("gpu_neural_offsets.json", offsets_all)
    write(
        "gpu_control_verification.json",
        {
            "device": torch.cuda.get_device_name(),
            "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "primary_gpu_replay": gpu_replay,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "wall_seconds": time.perf_counter() - start,
            "neural_model_receipts": models,
            "timings": timings,
            "neural_daily_records": len(daily),
            "limits": design["comparison_limits"],
        },
    )
    print(summary.to_string(), flush=True)
    print("GPU control complete", len(daily), "daily records", flush=True)


if __name__ == "__main__":
    main()
