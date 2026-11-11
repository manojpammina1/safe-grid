"""Paired BA effects and claim sensitivity on common validation prediction rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from safegrid.config.leakage_protocol import ARMS, CELLS
from safegrid.data.holdout import read_development
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.evaluation.cluster_stats import ba_bootstrap
from safegrid.evaluation.df_quality import forecast_quality_flags
from safegrid.evaluation.leakage import per_ba_metrics

ROOT = Path(__file__).resolve().parents[1]


def common_coverage(base, tables):
    metadata = pd.read_parquet(base / "cohort/dfin_wobs.parquet", columns=["ba_id", "split"])
    counts = metadata.groupby(["ba_id", "split"]).size()
    calendar = json.loads((ROOT / "data/processed/eia930_v5_t0_coverage.json").read_text())[
        "per_ba"
    ]
    rows = []
    for ba, splits in calendar.items():
        for split in ("train", "val"):
            expected = splits[split]["expected_hours"]
            retained = int(counts.loc[ba, split])
            rows.append(
                {
                    "ba_id": ba,
                    "split": split,
                    "calendar_hours": expected,
                    "retained_rows": retained,
                    "excluded_rows": expected - retained,
                    "unusable_pct_for_common_mask": 100 * (expected - retained) / expected,
                }
            )
    pd.DataFrame(rows).to_csv(tables / "common_cohort_coverage.csv", index=False)


def training_budgets(base, tables):
    frozen, budgets, grids = {}, [], []
    for cell in CELLS:
        frozen[cell] = {}
        for arm in ARMS:
            chosen = json.loads((base / cell / arm / "selected_settings.json").read_text())
            frozen[cell][arm] = chosen["selected"]
            for candidate in chosen["candidates"]:
                grids.append(
                    {
                        "cell": cell,
                        "arm": arm,
                        "settings": json.dumps(candidate["settings"], sort_keys=True),
                        "median_validation_nmae": candidate["median_validation_nmae"],
                        **{
                            key: value
                            for key, value in candidate["budget"].items()
                            if key in {"gradient_steps", "fit_seconds"}
                        },
                    }
                )
            for seed in range(1 if arm.endswith("lgbm") else 5):
                stats = json.loads(
                    (base / cell / arm / f"seed{seed}/metrics_per_ba.json").read_text()
                )["budget"]
                selected = stats.get("selected_epochs", stats.get("selected_round"))
                executed = stats.get("executed_epochs", stats.get("executed_rounds"))
                row = {
                    "cell": cell,
                    "arm": arm,
                    "seed": seed,
                    "epoch_cap_per_ba": stats.get("epoch_cap_per_ba"),
                    "selected_unit": "round"
                    if "selected_round" in stats
                    else "epoch"
                    if "selected_epochs" in stats
                    else "tree",
                    "selected": json.dumps(selected),
                    "executed": json.dumps(executed),
                    "gradient_steps": stats.get("gradient_steps"),
                    "fit_seconds": stats.get("fit_seconds"),
                    "settings": json.dumps(chosen["selected"], sort_keys=True),
                    "global_epochs_per_round": stats.get("global_epochs_per_round"),
                    "personal_epochs_per_round": stats.get("personal_epochs_per_round"),
                    "trees": json.dumps(stats.get("trees")),
                }
                budgets.append(row)
    pd.DataFrame(budgets).to_csv(tables / "training_budgets.csv", index=False)
    pd.DataFrame(grids).to_csv(tables / "selection_budgets.csv", index=False)
    (tables / "frozen_settings.json").write_text(json.dumps(frozen, indent=2, sort_keys=True))
    (tables / "compute_summary.json").write_text(
        json.dumps(
            {
                "successful_grid_fit_seconds": sum(row.get("fit_seconds", 0) for row in grids),
                "successful_additional_seed_fit_seconds": sum(
                    row.get("fit_seconds") or 0 for row in budgets if row["seed"] != 0
                ),
                "grid_candidates_without_time": sum("fit_seconds" not in row for row in grids),
                "additional_fits_without_time": sum(
                    row["fit_seconds"] is None for row in budgets if row["seed"] != 0
                ),
                "accounting": (
                    "Sum of measured task durations under concurrent load, not elapsed wall time "
                    "or isolated latency. Seed-0 selected fits are counted in their selection "
                    "grids only. Incomplete failed fits have UNKNOWN unlogged compute and "
                    "are excluded."
                ),
            },
            indent=2,
        )
    )


def summarize(base):
    source = read_development(
        ROOT / "data/processed/eia930_v5_t0_development.parquet",
        ["ba_id", "timestamp", "split", "demand", "demand_forecast"],
    )
    flags = forecast_quality_flags(source, BA_REPORTING_TIMEZONE)
    tables = base / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    common_coverage(base, tables)
    flags.to_csv(tables / "df_quality_days.csv", index=False)
    flags[flags.flagged].groupby(["ba_id", "split"]).size().unstack(fill_value=0).to_csv(
        tables / "df_quality_counts.csv"
    )
    flagged = set(zip(flags.loc[flags.flagged, "ba_id"], flags.loc[flags.flagged, "day"]))
    records, claims = [], []
    common_keys = None
    canonical = pd.read_parquet(
        base / "cohort/dfin_wobs.parquet", columns=["ba_id", "split", "demand", "demand_lag_168"]
    )
    canonical_train = canonical.loc[canonical.split == "train"]
    scales = (
        canonical_train.assign(
            error=(canonical_train.demand - canonical_train.demand_lag_168).abs()
        )
        .groupby("ba_id")
        .error.mean()
        .to_dict()
    )
    for cell in CELLS:
        cohort = pd.read_parquet(base / "cohort" / f"{cell}.parquet")
        means = cohort[cohort.split == "train"].groupby("ba_id").demand.mean().to_dict()
        for arm in (*ARMS, "seasonal_naive", "eia_df"):
            expected = 5 if arm in {"local", "centralized", "fedavg", "ditto"} else 1
            for seed in range(expected):
                path = base / cell / arm / f"seed{seed}" / "predictions.parquet"
                predictions = pd.read_parquet(path)
                keys = pd.MultiIndex.from_frame(predictions[["ba_id", "target_utc"]])
                if common_keys is None:
                    common_keys = keys
                elif not keys.equals(common_keys):
                    raise ValueError(f"Prediction rows differ for {path}")
                np.testing.assert_array_equal(
                    predictions.seasonal_naive,
                    canonical.loc[canonical.split == "val", "demand_lag_168"].to_numpy(),
                )
                keep = pd.Series(True, index=predictions.index)
                for ba, rows in predictions.groupby("ba_id"):
                    days = (
                        pd.to_datetime(rows.target_utc, utc=True)
                        .dt.tz_convert(BA_REPORTING_TIMEZONE[ba])
                        .dt.strftime("%Y-%m-%d")
                    )
                    keep.loc[rows.index] = [((ba, day) not in flagged) for day in days]
                for screen, rows in (("all", predictions), ("quality_screened", predictions[keep])):
                    metrics = per_ba_metrics(rows, means, BA_REPORTING_TIMEZONE, scales)
                    if set(metrics) != set(means):
                        raise ValueError(
                            f"The {screen} screen removed every validation row of a BA in {path}"
                        )
                    records.extend(
                        {
                            "cell": cell,
                            "arm": arm,
                            "seed": seed,
                            "screen": screen,
                            "ba_id": ba,
                            **values,
                        }
                        for ba, values in metrics.items()
                    )
                    model_mae = float((rows.y - rows.yhat).abs().mean())
                    df_mae = float((rows.y - rows.eia_df).abs().mean())
                    per_ba = (
                        rows.assign(df_error=(rows.y - rows.eia_df).abs())
                        .groupby("ba_id")
                        .df_error.mean()
                    )
                    ratios = np.array([metrics[ba]["mae"] / per_ba[ba] for ba in sorted(metrics)])
                    claims.append(
                        {
                            "cell": cell,
                            "arm": arm,
                            "seed": seed,
                            "screen": screen,
                            "pooled_improvement_pct": 100 * (1 - model_mae / df_mae),
                            "median_ba_improvement_pct": 100 * (1 - np.median(ratios)),
                            "bas_beating_df": int((ratios < 1).sum()),
                            "n_bas": len(ratios),
                        }
                    )
    detailed = pd.DataFrame(records)
    detailed.to_csv(tables / "per_ba_seed.csv", index=False)
    pd.DataFrame(claims).to_csv(tables / "claim_inflation.csv", index=False)
    ba = (
        detailed.groupby(["cell", "arm", "screen", "ba_id"])[
            ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h"]
        ]
        .mean()
        .reset_index()
    )
    ba.to_csv(tables / "per_ba.csv", index=False)
    ladder = []
    for (cell, arm, screen), part in ba.groupby(["cell", "arm", "screen"]):
        reference = ba[
            (ba.cell == cell) & (ba.arm == "local_lgbm") & (ba.screen == screen)
        ].set_index("ba_id")
        ratio = part.set_index("ba_id").nmae / reference.nmae
        ladder.append(
            {
                "cell": cell,
                "arm": arm,
                "screen": screen,
                **ba_bootstrap(part.nmae),
                "harm_share_vs_local_lgbm": float((ratio > 1.0).mean()),
                "harm_share_gt2pct_vs_local_lgbm": float((ratio > 1.02).mean()),
                "median_mase": float(part.mase.median()),
                "median_daily_peak_mae": float(part.daily_peak_mae.median()),
                "median_peak_timing_error_h": float(part.peak_timing_error_h.median()),
            }
        )
    pd.DataFrame(ladder).to_csv(tables / "leakage_ladder.csv", index=False)
    pairs = [(f"DF_{w}", f"dfin_{w}", f"dfout_{w}") for w in ("wobs", "wfcst", "wnone")]
    pairs += [(f"weather_oracle_{df}", f"{df}_wobs", f"{df}_wfcst") for df in ("dfin", "dfout")]
    pairs += [(f"weather_value_{df}", f"{df}_wfcst", f"{df}_wnone") for df in ("dfin", "dfout")]
    pairs += [("lag", "legacy_rowshift", "dfin_wobs")]
    effects = []
    for arm in ARMS:
        for screen in ("all", "quality_screened"):
            table = ba[(ba.arm == arm) & (ba.screen == screen)].pivot(
                index="ba_id", columns="cell", values="nmae"
            )
            for label, numerator, denominator in pairs:
                effects.append(
                    {
                        "effect": label,
                        "arm": arm,
                        "screen": screen,
                        "numerator": numerator,
                        "denominator": denominator,
                        **ba_bootstrap(table[numerator] / table[denominator]),
                    }
                )
    pd.DataFrame(effects).to_csv(tables / "effects.csv", index=False)
    training_budgets(base, tables)
    (tables / "analysis_protocol.json").write_text(
        json.dumps(
            {
                "split": "validation 2024 only",
                "seed_aggregation": "mean metric within BA, then BA median",
                "bootstrap": "10000 paired BA resamples, seed 2026",
                "df_quality_multiplier": 5,
                "df_quality_reference": "BA median daily EIA MAE on noninvalid training days",
                "quality_flags_used_in_model_selection": False,
                "common_validation_rows": len(common_keys),
            },
            indent=2,
        )
    )
    print(
        pd.DataFrame(ladder)
        .query("screen == 'all'")
        .pivot(index="cell", columns="arm", values="median")
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "outputs/leakage")
    summarize(parser.parse_args().base)
