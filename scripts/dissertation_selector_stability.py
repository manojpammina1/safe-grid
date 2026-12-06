"""Seed stability for the fixed same-information selector; never select a seed."""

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

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor


def main():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    from safegrid.pilot.research_inputs import check_exploratory_calendar

    check_exploratory_calendar(
        ROOT / "outputs/dissertation_pre_meeting_v1/action_bank_index.parquet"
    )
    out = ROOT / "outputs/dissertation_pre_meeting_v1"
    if (out / "selector_seed_stability.csv").exists():
        print("Selector seed controls exist; preserved")
        return
    with np.load(out / "action_bank.npz") as archive:
        X, losses = archive["features"], archive["losses"]
    meta = pd.read_parquet(out / "action_bank_index.parquet")
    train = meta.study_split.eq("development") & pd.to_datetime(meta.local_day).dt.month.isin(
        [1, 4, 7]
    )
    evaluation = meta.study_split.eq("exposed_exploratory")
    freeze = json.loads((out / "policy_freeze.json").read_text())
    rows, times = [], []
    for seed in range(20261204, 20261209):
        start = time.time()
        model = ExtraTreesRegressor(
            n_estimators=200,
            min_samples_leaf=freeze["selected_selector_min_leaf"],
            random_state=seed,
            n_jobs=8,
            max_features=1.0,
        )
        model.fit(X[train], losses[train])
        choices = model.predict(X[evaluation]).argmin(axis=1)
        part = meta.loc[evaluation, ["ba_id", "local_day", "scenario"]].copy()
        part["seed"] = seed
        part["action_index"] = choices
        part["loss_pct"] = losses[evaluation][np.arange(evaluation.sum()), choices]
        rows.append(part)
        times.append({"seed": seed, "seconds": time.time() - start})
    result = pd.concat(rows, ignore_index=True)
    result.to_parquet(out / "selector_seed_daily.parquet", index=False)
    result.groupby(["scenario", "seed"]).loss_pct.mean().to_csv(out / "selector_seed_stability.csv")
    (out / "selector_seed_design.json").write_text(
        json.dumps(
            {
                "frozen_leaf": freeze["selected_selector_min_leaf"],
                "seed_selection": (
                    "all five consecutive seeds reported, none selected on evaluation targets"
                ),
                "timing": times,
            },
            indent=2,
        )
    )
    print("Selector seed controls complete", len(result), "records", flush=True)


if __name__ == "__main__":
    main()
