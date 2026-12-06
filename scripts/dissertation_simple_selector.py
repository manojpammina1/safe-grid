"""Zero-parameter nearest-weather-product selector, with the same action bank."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    import sys

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from safegrid.pilot.research_inputs import check_exploratory_calendar

    out = root / "outputs/dissertation_pre_meeting_v1"
    check_exploratory_calendar(out / "action_bank_index.parquet")
    if (out / "simple_selector_summary.csv").exists():
        print("Simple selector outputs exist; preserved")
        return
    with np.load(out / "action_bank.npz") as archive:
        x, losses = archive["features"], archive["losses"]
        y, banks = archive["actuals"], archive["banks"]
    meta = pd.read_parquet(out / "action_bank_index.parquet")
    choice = np.where((x[:, 9] == 1) & (x[:, 1] < x[:, 0]), 1, 0)
    choice[x[:, 7] == 0] = 1
    choice[(x[:, 7] == 0) & (x[:, 8] == 0)] = 2
    forecast = banks[np.arange(len(meta)), choice]
    result = meta[meta.study_split.eq("exposed_exploratory")].copy()
    include = meta.study_split.eq("exposed_exploratory").to_numpy()
    result["policy"], result["action_index"] = "closest_source", choice[include]
    result["loss_pct"] = losses[include][np.arange(include.sum()), choice[include]]
    result["sf5"] = ((y - forecast) > 0.05 * y.max(axis=1)[:, None]).sum(axis=1)[include]
    result.to_parquet(out / "simple_selector_daily.parquet", index=False)
    result.groupby("scenario").agg(
        days=("loss_pct", "size"),
        mean_loss_pct=("loss_pct", "mean"),
        sf5_per100days=("sf5", lambda v: v.mean() * 100),
    ).to_csv(out / "simple_selector_summary.csv")
    (out / "simple_selector_design.json").write_text(
        json.dumps(
            {
                "status": "additional exploratory no-fit baseline",
                "parameters": 0,
                "rule": (
                    "choose current or cached HRRR with smaller mean discrepancy to GFS; "
                    "default current when GFS absent; identical availability conditions"
                ),
                "limitation": "GFS is a diverse product, not independent ground truth",
            },
            indent=2,
        )
    )
    print("Simple selector complete", len(result), "records")


if __name__ == "__main__":
    main()
