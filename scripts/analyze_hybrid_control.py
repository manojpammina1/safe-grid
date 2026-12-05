"""Exploratory validation control: match the hybrid's 50/50 weighting with pooled FT."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from safegrid.evaluation.cluster_stats import ba_bootstrap
from scripts.analyze_cold_start import read_metrics

ROOT = Path(__file__).resolve().parents[1]


def analyze():
    folder = ROOT / "outputs/cold_start/val"
    metrics = read_metrics(folder, "metrics.json")
    if len(metrics) != 7920 or set(metrics.onboarding) != {
        "2024-01-01",
        "2024-04-01",
        "2024-07-01",
        "2024-10-01",
    }:
        raise PermissionError("The hybrid control uses complete 2024 validation only")
    chosen = metrics[metrics.arm.isin(["local_lgbm", "pool_ft", "avg_local_fed"])]
    records = []
    for (ba, date, seed, k), part in chosen.groupby(["ba_id", "onboarding", "seed", "k"]):
        predictions = {}
        for row in part.itertuples():
            path = (
                folder
                / ba
                / date
                / f"seed{seed}/k{k}"
                / row.arm
                / row.variant
                / "predictions.parquet"
            )
            predictions[row.arm] = pd.read_parquet(path, columns=["target_utc", "y", "yhat"])
        local, pool, fed_hybrid = [
            predictions[arm] for arm in ("local_lgbm", "pool_ft", "avg_local_fed")
        ]
        for other in (pool, fed_hybrid):
            pd.testing.assert_series_equal(local.target_utc, other.target_utc)
            np.testing.assert_array_equal(local.y, other.y)
        pooled_hybrid = (local.yhat.to_numpy() + pool.yhat.to_numpy()) / 2
        records.append(
            {
                "ba_id": ba,
                "onboarding": date,
                "seed": seed,
                "k": k,
                "local_mae": float((local.y - local.yhat).abs().mean()),
                "pooled_hybrid_mae": float(np.abs(local.y.to_numpy() - pooled_hybrid).mean()),
                "fed_hybrid_mae": float((fed_hybrid.y - fed_hybrid.yhat).abs().mean()),
            }
        )
    frame = pd.DataFrame(records)
    frame.to_csv(folder / "hybrid_control_per_fold.csv", index=False)
    by_origin = frame.groupby(["ba_id", "onboarding", "k"])[
        ["local_mae", "pooled_hybrid_mae", "fed_hybrid_mae"]
    ].mean()
    by_origin["fed_hybrid_over_pooled_hybrid"] = (
        by_origin.fed_hybrid_mae / by_origin.pooled_hybrid_mae
    )
    by_origin["pooled_hybrid_over_local"] = by_origin.pooled_hybrid_mae / by_origin.local_mae
    by_origin["local_over_pooled_hybrid"] = by_origin.local_mae / by_origin.pooled_hybrid_mae
    ba = by_origin.groupby(["ba_id", "k"])[
        ["fed_hybrid_over_pooled_hybrid", "pooled_hybrid_over_local", "local_over_pooled_hybrid"]
    ].mean()
    ba.to_csv(folder / "hybrid_control_per_ba.csv")
    summaries = []
    for k in (30, 90, 365):
        part = ba.xs(k, level="k")
        for quantity in part.columns:
            values = part[quantity]
            summaries.append(
                {
                    "k": k,
                    "quantity": quantity,
                    **ba_bootstrap(values),
                    "harm_share": float((values < 0.98).mean())
                    if quantity == "local_over_pooled_hybrid"
                    else float((values > 1.02).mean()),
                    "harm_definition": "gain ratio <0.98"
                    if quantity == "local_over_pooled_hybrid"
                    else "error ratio >1.02",
                }
            )
    pd.DataFrame(summaries).to_csv(folder / "hybrid_control_summary.csv", index=False)
    (folder / "hybrid_control_protocol.json").write_text(
        json.dumps(
            {
                "scope": (
                    "Exploratory validation-only addition before preregistration; "
                    "no primary choices or hypotheses changed"
                ),
                "reason": (
                    "The only positive cold-start screen uses local+federated averaging. "
                    "Compare to an equally weighted local+pooled control before attributing "
                    "benefit to federation."
                ),
                "weights": [0.5, 0.5],
                "new_model_fits": 0,
                "rows": len(frame),
                "source": (
                    "Existing selected local_lgbm, pool_ft and avg_local_fed predictions, "
                    "whose hashes are in the validation-verification receipt"
                ),
                "aggregation": (
                    "mean MAE across seeds per BA/k/date, form paired error ratios, "
                    "mean dates within BA, median/10000-resample CI across BAs"
                ),
                "inference": (
                    "Descriptive only, no p value or new pass/fail criterion; "
                    "not added to best-federated selection"
                ),
            },
            indent=2,
        )
    )
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    analyze()
