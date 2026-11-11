"""Secondary validation coverage check with the main hyperparameters kept fixed."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from safegrid.config.leakage_protocol import ARMS
from safegrid.evaluation.cluster_stats import ba_bootstrap

ROOT = Path(__file__).resolve().parents[1]


def analyze():
    main = ROOT / "outputs/leakage"
    base = ROOT / "outputs/leakage_primary_sensitivity"
    original = pd.read_parquet(
        main / "cohort/dfout_wfcst.parquet", columns=["ba_id", "timestamp", "split", "demand"]
    )
    expanded = pd.read_parquet(
        base / "cohort/dfout_wfcst.parquet",
        columns=["ba_id", "timestamp", "split", "demand_forecast"],
    )
    old_counts = original.groupby(["ba_id", "split"]).size().unstack()
    new_counts = expanded.groupby(["ba_id", "split"]).size().unstack()
    coverage = pd.concat({"main": old_counts, "primary_eligible": new_counts}, axis=1)
    coverage.columns = ["_".join(column) for column in coverage.columns]
    coverage.to_csv(base / "cohort_coverage.csv")
    keys = ["ba_id", "timestamp"]
    expanded["excluded_by_shared_mask"] = ~pd.MultiIndex.from_frame(expanded[keys]).isin(
        pd.MultiIndex.from_frame(original[keys])
    )
    weather = pd.read_parquet(
        ROOT / "data/processed/eia930_v5_weather_approved.parquet", columns=[*keys, "temp_f"]
    )
    causes = expanded.merge(weather, on=keys, how="left", validate="one_to_one")
    causes = causes[causes.excluded_by_shared_mask].copy()
    missing_eia, missing_obs = causes.demand_forecast.isna(), causes.temp_f.isna()
    causes["reason"] = np.select(
        [missing_eia & missing_obs, missing_eia, missing_obs],
        ["missing_forecast_and_observation", "missing_forecast_only", "missing_observation_only"],
        default="other_shared_mask_requirements",
    )
    causes.groupby(["ba_id", "split", "reason"]).size().rename("rows").reset_index().to_csv(
        base / "cohort_drop_reasons.csv", index=False
    )
    means = original[original.split == "train"].groupby("ba_id").demand.mean()
    records, budgets = [], []
    for arm in ARMS:
        for seed in range(1 if arm.endswith("lgbm") else 5):
            folder = Path("dfout_wfcst") / arm / f"seed{seed}"
            before = pd.read_parquet(main / folder / "predictions.parquet")
            after = pd.read_parquet(base / folder / "predictions.parquet")
            shared = before[["ba_id", "target_utc", "y", "yhat"]].merge(
                after[["ba_id", "target_utc", "y", "yhat"]],
                on=["ba_id", "target_utc"],
                suffixes=("_main", "_expanded"),
                validate="one_to_one",
            )
            if len(shared) != len(before):
                raise ValueError("The main evaluation must be a subset of primary eligibility")
            np.testing.assert_array_equal(shared.y_main, shared.y_expanded)
            stats = json.loads((base / folder / "metrics_per_ba.json").read_text())
            budgets.append({"arm": arm, "seed": seed, **stats["budget"]})
            for ba, rows in shared.groupby("ba_id"):
                old_mae = float((rows.y_main - rows.yhat_main).abs().mean())
                new_mae = float((rows.y_main - rows.yhat_expanded).abs().mean())
                records.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "ba_id": ba,
                        "main_nmae_shared": old_mae / means[ba],
                        "expanded_nmae_shared_main_normalizer": new_mae / means[ba],
                        "expanded_nmae_all_eligible": stats["per_ba"][ba]["nmae"],
                        "shared_rows": len(rows),
                        "all_eligible_rows": stats["per_ba"][ba]["n"],
                    }
                )
    detailed = pd.DataFrame(records)
    detailed.to_csv(base / "per_ba_seed.csv", index=False)
    aggregate = (
        detailed.drop(columns="seed")
        .groupby(["arm", "ba_id"])
        .mean(numeric_only=True)
        .reset_index()
    )
    aggregate["shared_error_ratio_expanded_over_main"] = (
        aggregate.expanded_nmae_shared_main_normalizer / aggregate.main_nmae_shared
    )
    aggregate.to_csv(base / "per_ba.csv", index=False)
    tree = aggregate[aggregate.arm == "local_lgbm"].set_index("ba_id").expanded_nmae_all_eligible
    summaries = []
    for arm, part in aggregate.groupby("arm"):
        ratio = part.set_index("ba_id").expanded_nmae_all_eligible / tree
        summaries.append(
            {
                "arm": arm,
                "median_nmae_all_primary_eligible": float(part.expanded_nmae_all_eligible.median()),
                "harm_share_vs_local_lgbm_all_eligible": float((ratio > 1).mean()),
                **{
                    f"shared_error_ratio_{key}": value
                    for key, value in ba_bootstrap(
                        part.shared_error_ratio_expanded_over_main
                    ).items()
                    if key in {"median", "ci_lower", "ci_upper"}
                },
            }
        )
    pd.DataFrame(summaries).to_csv(base / "summary.csv", index=False)
    (base / "compute_summary.json").write_text(
        json.dumps(
            {
                "fit_inference_task_seconds": sum(row["fit_seconds"] for row in budgets),
                "model_seed_fits": len(budgets),
                "scope": (
                    "Additional validation sensitivity only; fixed main hyperparameters, "
                    "same caps, early stopping on expanded validation. Main and "
                    "cold-start protocol choices unchanged."
                ),
            },
            indent=2,
        )
    )
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    analyze()
