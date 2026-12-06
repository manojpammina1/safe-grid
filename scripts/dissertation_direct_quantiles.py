"""Direct cost-sensitive forecasting controls, trained on 2022/23 only.

Historical hyperparameters, feature lists and seeds are held fixed. Median
refits must reproduce the saved models before interpreting other quantiles.
This is an additional exploratory control, not a new confirmatory holdout.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from safegrid.features.weather import hdh_cdh
from safegrid.pilot.research_inputs import verify_research_inputs

OUT = ROOT / "outputs/dissertation_pre_meeting_v1"


def fit_one(job):
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    cell, ba, tau, features, params, train, validation, evaluation, reference = job
    start = time.time()
    params = dict(params, alpha=tau, objective="quantile", n_jobs=1)
    model = LGBMRegressor(**params)
    model.fit(train[features].fillna(0), train.demand)
    pv = model.predict(validation[features].fillna(0))
    error = float(np.max(abs(pv - reference))) if tau == 0.5 else None
    if error is not None and error > 1e-6:
        raise ValueError(f"Median model recovery failed {cell}/{ba}: {error}")
    residual = validation.demand.to_numpy() - pv
    records = []
    if cell == "weather":
        peak = evaluation.local_timestamp.dt.hour.between(12, 20).to_numpy()
        temperatures = {
            "fresh": evaluation.temp_clean,
            "cached": evaluation.temp_stale_6h,
            "fresh_neg2": evaluation.temp_clean - peak * 3.6,
            "fresh_pos2": evaluation.temp_clean + peak * 3.6,
            "cached_neg2": evaluation.temp_stale_6h - peak * 3.6,
        }
        for name, temp in temperatures.items():
            f = evaluation[features].copy()
            f["temp_fcst_f"] = np.asarray(temp)
            f["hdh_fcst"], f["cdh_fcst"] = hdh_cdh(f.temp_fcst_f)
            records.append((name, model.predict(f)))
    else:
        records.append(("none", model.predict(evaluation[features].fillna(0))))
    predictions = evaluation[["ba_id", "local_day", "timestamp"]].copy()
    for name, values in records:
        predictions[name] = values
    predictions["tau"] = tau
    stats = {
        "cell": cell,
        "ba_id": ba,
        "tau": tau,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "trees": params["n_estimators"],
        "num_leaves": params["num_leaves"],
        "seconds": time.time() - start,
        "median_recovery_max_difference_mw": error,
        "offsets": {str(c): float(np.quantile(residual, c / (1 + c))) for c in [2, 5, 10]},
        "validation_coverage_pct": float((validation.demand.to_numpy() <= pv).mean() * 100),
    }
    if abs(tau - 5 / 6) < 1e-12:
        directory = OUT / "direct_quantile_models" / cell
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, directory / (ba + ".joblib"))
    return predictions, stats


def main():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    from safegrid.pilot.research_inputs import check_exploratory_calendar

    check_exploratory_calendar(OUT / "matched_hourly_inputs.parquet")
    if (OUT / "direct_quantile_summary.csv").exists():
        print("Direct quantile controls exist; preserved")
        return
    verify_research_inputs(ROOT)
    evaluation = pd.read_parquet(OUT / "matched_hourly_inputs.parquet")
    evaluation = evaluation[evaluation.study_split.eq("exposed_exploratory")].copy()
    taus = [0.5, 2 / 3, 5 / 6, 10 / 11]
    design = {
        "status": (
            "additional exploratory control after initial inspection; no test-based selection"
        ),
        "train": "2022-01-08 through 2023-12-31 registered train rows",
        "validation": "2024 only, optional per-BA residual recalibration",
        "taus": taus,
        "costs": [2, 5, 10],
        "features_and_hyperparameters": (
            "same as frozen seed0 models; 500 trees, 31 leaves; only alpha changes"
        ),
        "workers": 4,
        "median_recovery_tolerance_mw": 1e-6,
        "no_defense_retraining": True,
    }
    (OUT / "direct_quantile_design.json").write_text(json.dumps(design, indent=2))
    jobs = []
    for pathcell, label in [("dfout_wfcst", "weather"), ("dfout_wnone", "none")]:
        artifact = joblib.load(
            ROOT / f"outputs/frozen_models/main/{pathcell}/local_lgbm/seed0/model.joblib"
        )
        features = artifact["features"]
        frame = pd.read_parquet(ROOT / f"outputs/leakage/cohort/{pathcell}.parquet")
        for ba, group in frame.groupby("ba_id", sort=True):
            train = group[group.split.eq("train")]
            val = group[group.split.eq("val")]
            original = artifact["models"][ba]._models[0.5]
            reference = original.predict(val[features].fillna(0))
            params = original.get_params()
            ev = evaluation[evaluation.ba_id.eq(ba)]
            for tau in taus:
                jobs.append((label, ba, tau, features, params, train, val, ev, reference))
    predictions, stats = [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fit_one, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            pred, record = future.result()
            predictions.append(pred)
            stats.append(record)
            if i % 20 == 0:
                print("Direct quantile models", i, "/", len(jobs), flush=True)
    weather = pd.concat([x for x in predictions if "fresh" in x], ignore_index=True)
    none = pd.concat([x for x in predictions if "none" in x], ignore_index=True)
    data = weather.merge(
        none[["ba_id", "timestamp", "tau", "none"]],
        on=["ba_id", "timestamp", "tau"],
        validate="one_to_one",
    )
    data = data.merge(
        evaluation[["ba_id", "timestamp", "demand"]],
        on=["ba_id", "timestamp"],
        validate="many_to_one",
    )
    data.to_parquet(OUT / "direct_quantile_hourly.parquet", index=False)
    (OUT / "direct_quantile_training.json").write_text(json.dumps(stats, indent=2))
    statsidx = {(s["cell"], s["ba_id"], s["tau"]): s for s in stats}
    normalizers = json.loads((OUT / "calibration.json").read_text())["daily_load_2024"]
    records = []
    for (ba, day, tau), group in data.groupby(["ba_id", "local_day", "tau"], sort=True):
        y = group.demand.to_numpy()
        for c in [2, 5, 10]:
            for mode in ["direct_raw", "direct_recalibrated_2024"]:
                for arm in ["fresh", "cached", "fresh_neg2", "fresh_pos2", "cached_neg2", "none"]:
                    pred = group[arm].to_numpy().copy()
                    if mode != "direct_raw":
                        cell = "none" if arm == "none" else "weather"
                        pred += statsidx[cell, ba, tau]["offsets"][str(c)]
                    error = y - pred
                    loss = float(
                        (np.maximum(-error, 0) + c * np.maximum(error, 0)).sum()
                        / normalizers[ba]
                        * 100
                    )
                    records.append(
                        {
                            "ba_id": ba,
                            "local_day": day,
                            "tau": tau,
                            "under_penalty": c,
                            "mode": mode,
                            "arm": arm,
                            "loss_pct": loss,
                            "coverage_pct": float((y <= pred).mean() * 100),
                            "sf5": int((error > 0.05 * y.max()).sum()),
                        }
                    )
    daily = pd.DataFrame(records)
    daily.to_parquet(OUT / "direct_quantile_daily.parquet", index=False)
    daily.groupby(["tau", "under_penalty", "mode", "arm"]).agg(
        days=("loss_pct", "size"),
        mean_loss_pct=("loss_pct", "mean"),
        coverage_pct=("coverage_pct", "mean"),
        sf5_per100days=("sf5", lambda x: x.mean() * 100),
    ).to_csv(OUT / "direct_quantile_summary.csv")
    print(
        "Direct quantile controls complete",
        len(daily),
        "daily records; median recovery max",
        max(s["median_recovery_max_difference_mw"] or 0 for s in stats),
        flush=True,
    )


if __name__ == "__main__":
    main()
