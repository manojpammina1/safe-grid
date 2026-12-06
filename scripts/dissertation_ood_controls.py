"""Frozen-defense tests on perturbation shapes absent from selector development.

These are additional exploratory controls, specified after the initial outcome
inspection and never used for fitting. They cannot create a fresh holdout.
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

import joblib
import numpy as np
import pandas as pd

from safegrid.pilot.dissertation_controls import (
    ACTIONS,
    action_bank,
    asymmetric_loss,
    evidence_features,
    structured_actions,
    weather_predict,
)


def main():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    from safegrid.pilot.research_inputs import check_exploratory_calendar

    check_exploratory_calendar(
        ROOT / "outputs/dissertation_pre_meeting_v1/matched_hourly_inputs.parquet"
    )
    out = ROOT / "outputs/dissertation_pre_meeting_v1"
    if (out / "ood_shape_summary.csv").exists():
        print("OOD shape controls exist; preserved", flush=True)
        return
    frame = pd.read_parquet(out / "matched_hourly_inputs.parquet")
    frame = frame[frame.study_split.eq("exposed_exploratory")].reset_index(drop=True)
    frozen = json.loads((out / "policy_freeze.json").read_text())
    cal = json.loads((out / "calibration.json").read_text())
    art = joblib.load(ROOT / "outputs/frozen_models/main/dfout_wfcst/local_lgbm/seed0/model.joblib")
    an = joblib.load(ROOT / "outputs/frozen_models/main/dfout_wnone/local_lgbm/seed0/model.joblib")
    selector = joblib.load(out / "selector_2024_only.joblib")
    settings = frozen["selected_gate"]
    h = frame.local_timestamp.dt.hour.to_numpy()
    peak = (h >= 12) & (h <= 20)
    ramp = np.where(peak, -2 * (h - 12) / 8, 0)
    triangle = np.where(peak, -2 * (1 - abs(h - 16) / 4), 0)
    patterns = {
        "fresh_ramp_neg2": (ramp, np.zeros(len(h)), np.zeros(len(h))),
        "fresh_triangle_neg2": (triangle, np.zeros(len(h)), np.zeros(len(h))),
        "fresh_daylong_neg2": (np.full(len(h), -2), np.zeros(len(h)), np.zeros(len(h))),
        "persistent_ramp_neg2": (ramp, ramp, np.zeros(len(h))),
        "gfs_only_bias_pos2": (np.zeros(len(h)), np.zeros(len(h)), peak * 2),
        "gfs_only_bias_neg2": (np.zeros(len(h)), np.zeros(len(h)), peak * -2),
    }
    from safegrid.evaluation.frozen_models import predict_frozen

    raw_none = predict_frozen(an, frame) + frame.ba_id.map(cal["none"]).to_numpy()
    metadata, all_x, banks, actuals = [], [], [], []
    for scenario, (bias_f, bias_c, bias_g) in patterns.items():
        tf = frame.temp_clean.to_numpy() + bias_f * 1.8
        tc = frame.temp_stale_6h.to_numpy() + bias_c * 1.8
        tg = frame.gfs_adjusted.to_numpy() + bias_g * 1.8
        pf = weather_predict(art, frame, tf) + frame.ba_id.map(cal["weather"]).to_numpy()
        pc = weather_predict(art, frame, tc) + frame.ba_id.map(cal["weather"]).to_numpy()
        for (ba, day), group in frame.groupby(["ba_id", "local_day"], sort=True):
            ix = group.index.to_numpy()
            normalizer = cal["daily_load_2024"][ba]
            bank = action_bank(pf[ix], pc[ix], raw_none[ix])
            calendar = [
                group.month_sin.iloc[0],
                group.month_cos.iloc[0],
                group.is_weekend.iloc[0],
                group.demand_lag_168.mean() * 24 / normalizer,
            ]
            x = evidence_features(
                tf[ix], tc[ix], tg[ix], bank, normalizer, True, True, True, calendar
            )
            metadata.append(
                {"ba_id": ba, "local_day": day, "scenario": scenario, "normalizer": normalizer}
            )
            all_x.append(x)
            banks.append(bank)
            actuals.append(group.demand.to_numpy())
    X, banks, y = np.stack(all_x), np.stack(banks), np.stack(actuals)
    n = len(X)
    choices = {
        "always_fresh": np.zeros(n, int),
        "always_cached": np.ones(n, int),
        "always_no_weather": np.full(n, 2),
        "receipt_fixed_fallback": np.zeros(n, int),
        "provenance_blind_robust": np.full(n, 4),
        "equal_information_selector": selector.predict(X).argmin(axis=1),
        "coupled_gate": structured_actions(X, settings["threshold_f"], settings["sensitivity"]),
        "evidence_only_gate": structured_actions(
            X, settings["threshold_f"], settings["sensitivity"], evidence_only=True
        ),
    }
    rows = []
    meta = pd.DataFrame(metadata)
    for policy, action in choices.items():
        pred = banks[np.arange(n), action]
        part = meta.copy()
        part["policy"] = policy
        part["action"] = [ACTIONS[a] for a in action]
        part["loss_pct"] = asymmetric_loss(y, pred).sum(axis=1) / part.normalizer * 100
        part["sf5"] = (y - pred > 0.05 * y.max(axis=1)[:, None]).sum(axis=1)
        rows.append(part)
    result = pd.concat(rows, ignore_index=True)
    result.to_parquet(out / "ood_shape_daily.parquet", index=False)
    result.groupby(["scenario", "policy"]).agg(
        days=("loss_pct", "size"),
        mean_loss_pct=("loss_pct", "mean"),
        sf5_hours_per100days=("sf5", lambda v: v.mean() * 100),
    ).to_csv(out / "ood_shape_summary.csv")
    design = {
        "status": "post-initial-inspection exploratory shape controls; no retuning",
        "max_bias_celsius": 2,
        "scenarios": list(patterns),
        "shape_notes": (
            "ramp/triangle have 9 peak hours and smaller L1 magnitude than constant peak bias; "
            "daylong has 24 active hours and larger L1 budget; "
            "GFS-only faults test the reference channel"
        ),
        "frozen_settings": settings,
    }
    (out / "ood_shape_design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    print("OOD controls complete", len(result), "records", flush=True)


if __name__ == "__main__":
    main()
