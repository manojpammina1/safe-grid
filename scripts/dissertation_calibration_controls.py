"""Calibration transport sensitivity, with policies and forecasters frozen.

Both global-BA and BA-month residual quantiles use 2024 only. All selected
policy actions stay unchanged: this tests scoring/calibration transport,
not a retuned defense and not an independent test set.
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
import time

import joblib
import numpy as np
import pandas as pd

from safegrid.evaluation.frozen_models import predict_frozen
from safegrid.pilot.dissertation_controls import asymmetric_loss


def main():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    from safegrid.pilot.research_inputs import check_exploratory_calendar

    check_exploratory_calendar(
        ROOT / "outputs/dissertation_pre_meeting_v1/action_bank_index.parquet"
    )
    start = time.time()
    out = ROOT / "outputs/dissertation_pre_meeting_v1"
    if (out / "calibration_transport_summary.csv").exists():
        print("Calibration controls already exist; preserved")
        return
    calibration = json.loads((out / "calibration.json").read_text())
    residuals = {}
    for cell, label in [("dfout_wfcst", "weather"), ("dfout_wnone", "none")]:
        frame = pd.read_parquet(ROOT / f"outputs/leakage/cohort/{cell}.parquet")
        frame = frame[frame.split.eq("val")].copy().reset_index(drop=True)
        artifact = joblib.load(
            ROOT / f"outputs/frozen_models/main/{cell}/local_lgbm/seed0/model.joblib"
        )
        frame["residual"] = frame.demand - predict_frozen(artifact, frame)
        frame["month"] = frame.local_timestamp.dt.month
        residuals[label] = frame[["ba_id", "month", "residual"]]
    with np.load(out / "action_bank.npz") as archive:
        arrays = {k: archive[k] for k in archive.files}
    meta = pd.read_parquet(out / "action_bank_index.parquet")
    mask = meta.study_split.eq("exposed_exploratory").to_numpy()
    meta = meta[mask].reset_index(drop=True)
    banks, actuals, features = (
        arrays["banks"][mask],
        arrays["actuals"][mask],
        arrays["features"][mask],
    )
    oldw = meta.ba_id.map(calibration["weather"]).to_numpy()[:, None]
    oldn = meta.ba_id.map(calibration["none"]).to_numpy()[:, None]
    is_cached, is_none = features[:, 7] == 0, features[:, 8] == 0
    fresh_raw = banks[:, 0] - np.where((is_cached & is_none)[:, None], oldn, oldw)
    cached_raw = banks[:, 1] - np.where(is_none[:, None], oldn, oldw)
    none_raw = banks[:, 2] - oldn
    months = pd.to_datetime(meta.local_day).dt.month
    keys = pd.MultiIndex.from_arrays([meta.ba_id, months])
    rows, offsets = [], []
    for under in [2, 5, 10]:
        for mode in ["global_ba", "ba_month"]:
            off = {}
            for label, res in residuals.items():
                group = ["ba_id"] if mode == "global_ba" else ["ba_id", "month"]
                q = res.groupby(group).residual.quantile(under / (1 + under))
                off[label] = (
                    meta.ba_id.map(q).to_numpy()[:, None]
                    if mode == "global_ba"
                    else q.reindex(keys).to_numpy()[:, None]
                )
                for index, value in q.items():
                    offsets.append(
                        {
                            "mode": mode,
                            "under_penalty": under,
                            "model": label,
                            "group": str(index),
                            "offset_mw": value,
                        }
                    )
            fresh = fresh_raw + np.where(
                (is_cached & is_none)[:, None], off["none"], off["weather"]
            )
            cached = cached_raw + np.where(is_none[:, None], off["none"], off["weather"])
            none = none_raw + off["none"]
            hedge = (cached + none) / 2
            base = np.stack([fresh, cached, none, hedge], axis=1)
            # Action definition frozen to original c5 robust-envelope policy.
            robust = (base.min(axis=1) + 5 * base.max(axis=1)) / 6
            new_banks = np.concatenate([base, robust[:, None, :]], axis=1)
            if mode == "global_ba" and under == 5:
                if not np.allclose(new_banks, banks, atol=1e-7):
                    raise AssertionError("Original calibration reconstruction failed")
            for name in [k for k in arrays if k.startswith("policy_")]:
                choice = arrays[name][mask]
                pred = new_banks[np.arange(len(meta)), choice]
                loss = asymmetric_loss(actuals, pred, under).sum(axis=1) / meta.normalizer * 100
                coverage = (actuals <= pred).mean(axis=1) * 100
                sf5 = (actuals - pred > 0.05 * actuals.max(axis=1)[:, None]).sum(axis=1)
                part = meta[["ba_id", "local_day", "scenario"]].copy()
                part["mode"], part["under_penalty"], part["policy"] = mode, under, name[7:]
                part["loss_pct"], part["coverage_pct"], part["sf5"] = loss, coverage, sf5
                rows.append(part)
    result = pd.concat(rows, ignore_index=True)
    result.to_parquet(out / "calibration_transport_daily.parquet", index=False)
    result.groupby(["mode", "under_penalty", "scenario", "policy"]).agg(
        days=("loss_pct", "size"),
        mean_loss_pct=("loss_pct", "mean"),
        coverage_pct=("coverage_pct", "mean"),
        sf5_per100days=("sf5", lambda v: v.mean() * 100),
    ).to_csv(out / "calibration_transport_summary.csv")
    result[result.scenario.eq("clean")].groupby(["mode", "under_penalty", "policy", "ba_id"]).agg(
        coverage_pct=("coverage_pct", "mean"), mean_loss_pct=("loss_pct", "mean")
    ).to_csv(out / "calibration_transport_by_ba.csv")
    pd.DataFrame(offsets).to_csv(out / "calibration_offsets_all.csv", index=False)
    print(
        "Completed",
        len(result),
        "paired calibration cells in",
        round(time.time() - start, 1),
        "seconds",
        flush=True,
    )


if __name__ == "__main__":
    main()
