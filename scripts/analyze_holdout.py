"""Approved holdout analyses, with all models and choices frozen on validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from safegrid.config.leakage_protocol import ARMS, CELLS
from safegrid.data.holdout import require_holdout_authorization
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.evaluation.cluster_stats import ba_bootstrap
from safegrid.evaluation.df_quality import forecast_quality_flags
from safegrid.evaluation.frozen_models import file_sha256
from safegrid.evaluation.leakage import per_ba_metrics
from safegrid.evaluation.registered_analysis import cold_start_ratios, registered_hypotheses
from scripts.analyze_cold_start import read_metrics
from scripts.run_cold_start import variant_name
from scripts.run_leakage_audit import ROOT


def summarize_leakage(base, calendar, split):
    source = pd.read_parquet(
        calendar, columns=["ba_id", "timestamp", "split", "demand", "demand_forecast"]
    )
    all_common = pd.read_parquet(base / "cohort/cold_start.parquet", columns=["ba_id", "split"])
    coverage = source.groupby(["ba_id", "split"]).size().rename("calendar_hours").to_frame()
    coverage["missing_or_nonpositive_targets"] = (
        source.demand.isna().groupby([source.ba_id, source.split]).sum()
    )
    coverage["common_eligible_hours"] = all_common.groupby(["ba_id", "split"]).size()
    coverage["unusable_common_pct"] = 100 * (
        1 - coverage.common_eligible_hours / coverage.calendar_hours
    )
    flags = forecast_quality_flags(source, BA_REPORTING_TIMEZONE)
    tables = base / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(tables / "common_cohort_coverage.csv")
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
                path = base / "main" / cell / arm / f"seed{seed}" / "predictions.parquet"
                predictions = pd.read_parquet(path)
                keys = pd.MultiIndex.from_frame(predictions[["ba_id", "target_utc"]])
                if common_keys is None:
                    common_keys = keys
                elif not keys.equals(common_keys):
                    raise ValueError(f"Prediction rows differ for {path}")
                np.testing.assert_array_equal(
                    predictions.seasonal_naive,
                    canonical.loc[canonical.split == split, "demand_lag_168"].to_numpy(),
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
    (tables / "analysis_protocol.json").write_text(
        json.dumps(
            {
                "split": split,
                "seed_aggregation": "mean metric within BA, then BA median",
                "bootstrap": "10000 paired BA resamples, seed 2026",
                "df_quality_multiplier": 5,
                "df_quality_reference": "BA median daily EIA MAE on noninvalid training days",
                "quality_flags_used_in_model_selection": False,
                "common_scoring_rows": len(common_keys),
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


def summarize_cold_start(folder, leakage, protocol, split):
    frame = read_metrics(folder, "metrics.json")
    cold = protocol["cold_start"]
    expected = (
        len(protocol["bas"])
        * len(cold[f"{split}_onboarding"])
        * len(cold["seeds"])
        * len(cold["k_days"])
        * 11
    )
    if (
        len(frame) != expected
        or frame.duplicated(["ba_id", "k", "onboarding", "seed", "arm"]).any()
    ):
        raise ValueError("Cold-start scoring is incomplete or duplicated")
    if set(frame.ba_id) != set(protocol["bas"]):
        raise ValueError("Cold-start BA cohort changed")
    grouped = (
        frame.groupby(["ba_id", "k", "arm"])[
            ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h"]
        ]
        .mean()
        .reset_index()
    )
    grouped.to_csv(folder / "per_ba.csv", index=False)
    ratios, decomposition = cold_start_ratios(frame, cold)
    ratios.to_csv(folder / "per_ba_ratios.csv", index=False)
    decomposition.to_csv(folder / "decomposition.csv", index=False)
    full = pd.read_csv(leakage / "tables/per_ba.csv")
    primary = full[(full.cell == protocol["leakage"]["primary_cell"]) & (full.screen == "all")]
    hypotheses = registered_hypotheses(primary, frame, ratios, protocol)
    hypotheses["split"] = split
    hypotheses["role"] = (
        "primary preregistered evaluation"
        if split == "H1"
        else "prespecified temporal robustness; same frozen choices"
    )
    hypotheses.to_csv(folder / "hypotheses.csv", index=False)
    fold = frame.groupby(["ba_id", "k", "onboarding", "arm"]).nmae.mean().unstack("arm")
    secondary = []
    for k in [30, 90]:
        values = (fold.fed_ft / fold.local_lgbm).xs(k, level="k").groupby(level="ba_id").mean()
        interval = ba_bootstrap(values)
        harmed = int((values > 1).sum())
        secondary.append(
            {
                "k": k,
                "quantity": "fed_ft/local_lgbm",
                **interval,
                "any_error_harmed_BAs": harmed,
                "v4_secondary_practical_pass": interval["median"] <= 0.95
                and interval["ci_upper"] < 1
                and harmed <= 4,
            }
        )
    pd.DataFrame(secondary).to_csv(folder / "v4_original_secondary.csv", index=False)
    banks = []
    for path in (folder.parent / "cache").glob("*/manifest.json"):
        bank = json.loads(path.read_text())
        cfg = bank["configuration"]
        if cfg["target"] in bank["donor_ids"] or set(bank["donor_ids"]) != set(protocol["bas"]) - {
            cfg["target"]
        }:
            raise ValueError("Target contamination or missing donor")
        banks.append(
            {
                "target": cfg["target"],
                "onboarding": cfg["date"],
                "seed": cfg["seed"],
                "family": cfg["arm"],
                **{
                    k: bank[k]
                    for k in [
                        "donor_rows",
                        "gradient_steps",
                        "model_bytes",
                        "centralized_raw_bytes",
                        "pretraining_bytes",
                        "fit_seconds_this_run",
                    ]
                },
            }
        )
    if (
        len(banks)
        != len(protocol["bas"]) * len(cold[f"{split}_onboarding"]) * len(cold["seeds"]) * 2
    ):
        raise ValueError("Donor cache is incomplete")
    pd.DataFrame(banks).to_csv(folder / "donor_budgets.csv", index=False)
    frame.to_csv(folder / "compute_and_metrics.csv", index=False)
    (folder / "compute_summary.json").write_text(
        json.dumps(
            {
                "unique_donor_fit_seconds": sum(r["fit_seconds_this_run"] for r in banks),
                "selected_adaptation_seconds": float(frame.seconds.sum()),
                "accounting": (
                    "Measured concurrent task durations, not wall time; donor fits counted once. "
                    "Payload bytes computed, not metered. Failed unlogged compute UNKNOWN."
                ),
            },
            indent=2,
        )
    )
    print(hypotheses.to_string(index=False), flush=True)


def summarize_primary_coverage(base):
    records = []
    for path in sorted((base / "primary_coverage/dfout_wfcst").glob("*/seed*/metrics_per_ba.json")):
        metrics = json.loads(path.read_text())
        records.extend(
            {"arm": path.parents[1].name, "seed": int(path.parent.name[4:]), "ba_id": ba, **v}
            for ba, v in metrics["per_ba"].items()
        )
    frame = pd.DataFrame(records)
    if len(frame) != 23 * 20:
        raise ValueError("Primary-coverage metrics are incomplete")
    frame.to_csv(base / "tables/primary_coverage_per_ba_seed.csv", index=False)
    grouped = (
        frame.groupby(["arm", "ba_id"])[
            ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h"]
        ]
        .mean()
        .reset_index()
    )
    grouped.to_csv(base / "tables/primary_coverage_per_ba.csv", index=False)
    means = pd.read_parquet(base / "cohort/dfout_wfcst.parquet")
    means = means.loc[means.split == "train"].groupby("ba_id").demand.mean()
    paired = []
    for arm in ARMS:
        for seed in range(1 if arm.endswith("lgbm") else 5):
            part = Path("dfout_wfcst") / arm / f"seed{seed}"
            before = pd.read_parquet(base / "main" / part / "predictions.parquet")
            after = pd.read_parquet(base / "primary_coverage" / part / "predictions.parquet")
            shared = before[["ba_id", "target_utc", "y", "yhat"]].merge(
                after[["ba_id", "target_utc", "y", "yhat"]],
                on=["ba_id", "target_utc"],
                suffixes=("_main", "_expanded"),
                validate="one_to_one",
            )
            if len(shared) != len(before):
                raise ValueError("Primary eligibility must include all common scoring rows")
            np.testing.assert_array_equal(shared.y_main, shared.y_expanded)
            for ba, rows in shared.groupby("ba_id"):
                paired.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "ba_id": ba,
                        "main_nmae_shared": float(
                            (rows.y_main - rows.yhat_main).abs().mean() / means[ba]
                        ),
                        "expanded_nmae_shared_main_normalizer": float(
                            (rows.y_main - rows.yhat_expanded).abs().mean() / means[ba]
                        ),
                    }
                )
    paired = pd.DataFrame(paired)
    paired.to_csv(base / "tables/primary_shared_per_ba_seed.csv", index=False)
    paired = (
        paired.groupby(["arm", "ba_id"])[
            ["main_nmae_shared", "expanded_nmae_shared_main_normalizer"]
        ]
        .mean()
        .reset_index()
    )
    paired["expanded_over_main_shared_error"] = (
        paired.expanded_nmae_shared_main_normalizer / paired.main_nmae_shared
    )
    paired.to_csv(base / "tables/primary_shared_per_ba.csv", index=False)


def summarize_hybrid_control(folder, protocol, split):
    """Fixed 50/50 pooled control; no new fit, choice, p-value or hypothesis."""
    cold = protocol["cold_start"]
    records, proofs = [], []
    for ba in cold["target_bas"]:
        for date in cold[f"{split}_onboarding"]:
            for seed in cold["seeds"]:
                for k in cold["k_days"]:
                    root = folder / ba / date / f"seed{seed}/k{k}"
                    frames, paths = {}, {}
                    for arm in ["local_lgbm", "pool_ft", "avg_local_fed"]:
                        variant = variant_name(cold["selected_adaptation"]["settings"].get(arm, {}))
                        path = root / arm / variant / "predictions.parquet"
                        if not path.is_file():
                            raise ValueError("The frozen hybrid-control component is missing")
                        paths[arm] = path
                        frames[arm] = pd.read_parquet(path)
                    local, pool, fed = (
                        frames[a] for a in ["local_lgbm", "pool_ft", "avg_local_fed"]
                    )
                    for other in [pool, fed]:
                        pd.testing.assert_frame_equal(
                            local[["ba_id", "target_utc", "origin_utc", "y"]],
                            other[["ba_id", "target_utc", "origin_utc", "y"]],
                        )
                    derived = local.copy()
                    derived["yhat"] = (local.yhat + pool.yhat) / 2
                    path = (
                        folder
                        / "controls"
                        / ba
                        / date
                        / f"seed{seed}/k{k}/local_pooled_predictions.parquet"
                    )
                    if path.exists():
                        pd.testing.assert_frame_equal(pd.read_parquet(path), derived)
                    else:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        derived.to_parquet(path, index=False)
                    records.append(
                        {
                            "ba_id": ba,
                            "onboarding": date,
                            "seed": seed,
                            "k": k,
                            "local": float((local.y - local.yhat).abs().mean()),
                            "pool_hybrid": float((derived.y - derived.yhat).abs().mean()),
                            "fed_hybrid": float((fed.y - fed.yhat).abs().mean()),
                        }
                    )
                    proofs.append(
                        {
                            "path": str(path.resolve().relative_to(ROOT)),
                            "sha256": file_sha256(path),
                            "sources": {
                                arm: {
                                    "path": str(p.resolve().relative_to(ROOT)),
                                    "sha256": file_sha256(p),
                                }
                                for arm, p in paths.items()
                            },
                        }
                    )
    frame = pd.DataFrame(records)
    frame.to_csv(folder / "hybrid_control_per_fold.csv", index=False)
    grouped = frame.groupby(["ba_id", "k", "onboarding"])[
        ["local", "pool_hybrid", "fed_hybrid"]
    ].mean()
    summaries, paired = [], []
    for k in cold["k_days"]:
        value = grouped.xs(k, level="k")
        for name, ratios in {
            "fed_hybrid/pool_hybrid": value.fed_hybrid / value.pool_hybrid,
            "pool_hybrid/local_best_error": value.pool_hybrid / value.local,
            "local_best/pool_hybrid_gain": value.local / value.pool_hybrid,
        }.items():
            by_ba = ratios.groupby(level="ba_id").mean()
            paired.extend(
                {"ba_id": ba, "k": k, "quantity": name, "ratio": v} for ba, v in by_ba.items()
            )
            summaries.append(
                {
                    "k": k,
                    "quantity": name,
                    **ba_bootstrap(by_ba),
                    "harm_share": float(
                        (by_ba < 0.98).mean() if name.endswith("gain") else (by_ba > 1.02).mean()
                    ),
                }
            )
    pd.DataFrame(paired).to_csv(folder / "hybrid_control_per_ba.csv", index=False)
    pd.DataFrame(summaries).to_csv(folder / "hybrid_control_summary.csv", index=False)
    (folder / "hybrid_control_proof.json").write_text(
        json.dumps(
            {
                "split": split,
                "files": proofs,
                "role": (
                    "Registered secondary descriptive 50/50 local/pooled control; "
                    "no fits or changed primary choices"
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["H1", "H2"], required=True)
    parser.add_argument("--prereg", type=Path, default=ROOT / "configs/prereg_b.yaml")
    parser.add_argument("--freeze", type=Path, default=ROOT / "configs/freeze_b.json")
    parser.add_argument("--h1-receipt", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--leakage", type=Path, required=True)
    parser.add_argument("--cold-start", type=Path, required=True)
    args = parser.parse_args()
    require_holdout_authorization(
        args.split, prereg=args.prereg, freeze=args.freeze, h1_receipt=args.h1_receipt
    )
    protocol = yaml.safe_load(args.prereg.read_text())
    summarize_leakage(args.leakage, args.data / "calendar.parquet", args.split)
    summarize_primary_coverage(args.leakage)
    summarize_cold_start(args.cold_start / args.split, args.leakage, protocol, args.split)
    summarize_hybrid_control(args.cold_start / args.split, protocol, args.split)
