"""Select global validation adaptation settings, then summarize paired BA results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from safegrid.data.holdout import read_development
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.evaluation.cluster_stats import ba_bootstrap, holm

ROOT = Path(__file__).resolve().parents[1]


def read_metrics(folder, filename):
    rows = []
    for path in sorted(folder.glob(f"*/*/seed*/{filename}")):
        rows.extend(json.loads(path.read_text())["metrics"])
    if not rows:
        raise ValueError(f"No completed {filename} folds in {folder}")
    return pd.DataFrame(rows)


def select(folder):
    frame = read_metrics(folder, "sweep.json")
    counts = frame.groupby(["arm", "variant"]).size()
    settings, scores = {}, []
    for arm in ("local_lgbm", "local_mlp", "pool_ft", "fed_ft", "fed_prox_ft"):
        subset = frame[frame.arm == arm]
        sizes = counts.loc[arm]
        if sizes.nunique() != 1 or sizes.iloc[0] != 20 * 4 * 3:
            raise ValueError(f"Incomplete validation sweep for {arm}: {sizes.to_dict()}")
        means = subset.groupby(["variant", "ba_id"]).nmae.mean()
        candidates = means.groupby("variant").median().sort_values(kind="stable")
        best = candidates.index[0]
        settings[arm] = subset.loc[subset.variant == best, "settings"].iloc[0]
        scores.extend(
            {"arm": arm, "variant": variant, "median_nmae": value}
            for variant, value in candidates.items()
        )
    # Federation cost must compare identical adaptation epochs and learning rates.
    paired = frame[frame.arm.isin(["pool_ft", "fed_ft"])].copy()
    paired["matched_settings"] = paired.settings.map(
        lambda value: json.dumps(value, sort_keys=True)
    )
    joint = paired.groupby(["matched_settings", "ba_id"]).nmae.mean()
    joint_scores = joint.groupby("matched_settings").median().sort_values(kind="stable")
    shared = json.loads(joint_scores.index[0])
    settings["pool_ft"] = settings["fed_ft"] = shared
    proximal = frame[frame.arm == "fed_prox_ft"]
    eligible = proximal.settings.map(
        lambda value: value["epochs"] == shared["epochs"] and value["lr"] == shared["lr"]
    )
    variants = proximal.loc[eligible].groupby(["variant", "ba_id"]).nmae.mean()
    best_proximal = variants.groupby("variant").median().sort_values(kind="stable").index[0]
    settings["fed_prox_ft"] = proximal.loc[proximal.variant == best_proximal, "settings"].iloc[0]
    payload = {
        "settings": settings,
        "selection": (
            "median BA nMAE across all dates/k; pool_ft and fed_ft share epochs/LR selected "
            "jointly across both arms; proximal lambda selected at that same adaptation budget"
        ),
        "shared_ft_candidates": [
            {"settings": json.loads(key), "median_joint_nmae": float(value)}
            for key, value in joint_scores.items()
        ],
        "split": "val",
        "seed": 0,
        "candidates": scores,
    }
    (folder / "selected_settings.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


def gate(folder):
    frame = read_metrics(folder, "gate.json")
    if frame.ba_id.nunique() != 20 or len(frame) != 80:
        raise ValueError("The cold-start gate requires all 20 BAs and four arms")
    table = frame.pivot(index="ba_id", columns="arm", values="nmae")
    ratio = table.pool_ft / table.local_lgbm
    report = {
        "median_pool_ft_over_local_lgbm": float(ratio.median()),
        "bas_improved_at_least_5pct": int((ratio <= 0.95).sum()),
        "pass": bool(ratio.median() <= 0.95 and (ratio <= 0.95).sum() >= 12),
        "definition": "median pool/local <=0.95 and >=12 BA ratios <=0.95",
    }
    table["pool_ft_over_local_lgbm"] = ratio
    table.to_csv(folder / "gate_per_ba.csv")
    (folder / "gate_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


def characteristics(folder, metrics, ratios, leakage):
    """Descriptive load/history/climate associations, without extra model selection."""
    raw = read_development(
        ROOT / "data/processed/eia930_v5_t0_development.parquet",
        ["timestamp", "ba_id", "demand"],
    )
    primary = pd.read_parquet(
        leakage / "cohort/dfout_wfcst.parquet",
        columns=["ba_id", "timestamp", "split", "temp_fcst_f"],
    )
    training = primary.loc[primary.split == "train"].copy()
    training["month_utc"] = training.timestamp.dt.month
    climate = training.groupby(["ba_id", "month_utc"]).temp_fcst_f.mean().unstack()
    if climate.shape != (20, 12) or climate.isna().any().any():
        raise ValueError("Climate descriptors require all 20 BA training profiles")
    distances = {}
    for ba, profile in climate.iterrows():
        other = climate.drop(index=ba)
        distances[ba] = float(np.sqrt(((other - profile) ** 2).mean(axis=1)).mean() / 1.8)
    chosen = metrics[(metrics.arm == "local_lgbm") & (metrics.seed == 0)].copy()
    cvs = []
    for row in chosen.itertuples():
        zone = BA_REPORTING_TIMEZONE[row.ba_id]
        date = pd.Timestamp(row.onboarding)
        first = (date - pd.Timedelta(days=row.k)).tz_localize(zone).tz_convert("UTC")
        cutoff = date.tz_localize(zone).tz_convert("UTC") - pd.Timedelta(hours=2)
        observed = raw.loc[
            (raw.ba_id == row.ba_id) & raw.timestamp.between(first, cutoff), "demand"
        ].dropna()
        cvs.append(float(observed.std() / observed.mean()))
    chosen["load_coefficient_of_variation"] = cvs
    columns = [
        "normalization",
        "load_coefficient_of_variation",
        "expected_history_hours",
        "available_history_hours",
        "missing_history_hours",
        "fitted_target_rows",
    ]
    result = chosen.groupby(["ba_id", "k"])[columns].mean().reset_index()
    result["climate_distance_c"] = result.ba_id.map(distances)
    result = result.merge(ratios[["ba_id", "k", "NFB"]], on=["ba_id", "k"], validate="one_to_one")
    result.to_csv(folder / "per_ba_characteristics.csv", index=False)
    associations = []
    for k, part in result.groupby("k"):
        for variable in (*columns, "climate_distance_c"):
            if part[variable].nunique() < 2:
                rho, reason = None, "UNKNOWN: descriptor is constant across BAs"
            else:
                rho, reason = float(spearmanr(part[variable], part.NFB).statistic), ""
            associations.append(
                {
                    "k": k,
                    "descriptor": variable,
                    "spearman_rho": rho,
                    "n_bas": len(part),
                    "note": reason,
                }
            )
    pd.DataFrame(associations).to_csv(folder / "descriptive_associations.csv", index=False)
    (folder / "characteristics_protocol.json").write_text(
        json.dumps(
            {
                "history": "Mean across four onboarding dates; legal raw k-day observations only",
                "normalization": "mean target history load (MW)",
                "load_coefficient_of_variation": (
                    "sample standard deviation / mean target history load"
                ),
                "climate_distance_c": (
                    "Mean over the 19 donors of RMS differences between 12 UTC-month mean HRRR "
                    "temperature profiles on 2022-2023 training rows, converted to Celsius"
                ),
                "inference": "Descriptive BA Spearman correlations only; no confirmatory p values",
            },
            indent=2,
        )
    )


def donor_budgets(folder):
    profile = json.loads((folder.parent / "profile.json").read_text())
    banks, rows = {}, []
    for path in (folder.parent / "cache").glob("*/manifest.json"):
        info = json.loads(path.read_text())
        config = info["configuration"]
        family = config["arm"]
        if (
            config["cohort_sha256"] != profile["cohort_sha256"]
            or config["training_source_sha256"] != profile["training_source_sha256"]
            or config["budget"] != profile[f"{family}_budget"]
            or config["lr"] != profile[f"{family}_lr"]
        ):
            continue
        if len(info["donor_ids"]) != 19 or config["target"] in info["donor_ids"]:
            raise ValueError("Donor cache contains an invalid leave-one-BA-out cohort")
        key = config["target"], config["date"], config["seed"], family
        if key in banks:
            raise ValueError("Duplicate donor bank for the frozen profile")
        banks[key] = info
        rows.append(
            {
                "target": key[0],
                "onboarding": key[1],
                "seed": key[2],
                "family": family,
                "fixed_epochs_or_rounds": config["budget"],
                "lr": config["lr"],
                **{
                    name: info[name]
                    for name in (
                        "donor_rows",
                        "gradient_steps",
                        "model_bytes",
                        "pretraining_bytes",
                        "centralized_raw_bytes",
                        "fit_seconds_this_run",
                    )
                },
            }
        )
    if len(banks) != 480:
        raise ValueError(f"Expected 480 unique validation donor models, found {len(banks)}")
    pd.DataFrame(rows).to_csv(folder / "donor_budgets.csv", index=False)
    return banks


def analyze(folder, leakage):
    frame = read_metrics(folder, "metrics.json")
    if len(frame) != 20 * 4 * 3 * 3 * 11:
        raise ValueError(f"Full validation requires 7920 arm-fold rows, found {len(frame)}")
    if frame.duplicated(["ba_id", "k", "onboarding", "seed", "arm"]).any():
        raise ValueError("Duplicate cold-start arm-fold metrics")
    if frame.ba_id.nunique() != 20 or set(frame.k) != {30, 90, 365} or set(frame.seed) != {0, 1, 2}:
        raise ValueError("Incomplete cold-start BA/history/seed coverage")
    banks = donor_budgets(folder)
    grouped = (
        frame.groupby(["ba_id", "k", "arm"])[
            ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h"]
        ]
        .mean()
        .reset_index()
    )
    grouped.to_csv(folder / "per_ba.csv", index=False)
    table = grouped.pivot(index=["ba_id", "k"], columns="arm", values="nmae")
    by_origin = frame.groupby(["ba_id", "k", "onboarding", "arm"]).nmae.mean().unstack("arm")
    global_scores = table.groupby(level="ba_id").mean().median()
    local = (
        "local_mlp" if global_scores.local_mlp < 0.98 * global_scores.local_lgbm else "local_lgbm"
    )
    choices = {}
    rows, hypotheses, per_ba_ratios = [], [], []
    for k in (30, 90, 365):
        part = table.xs(k, level="k")
        personal = part[["fed_prox_ft", "ditto_join"]].median().idxmin()
        best_fed = (
            part[["fed_zs", "fed_ft", "fed_prox_ft", "ditto_join", "avg_local_fed"]]
            .median()
            .idxmin()
        )
        choices[str(k)] = {"best_personalized": personal, "best_federated": best_fed}
        fold = by_origin.xs(k, level="k")
        fold_ratios = {
            "TG": fold[local] / fold.pool_ft,
            "FC": fold.fed_ft / fold.pool_ft,
            "PE": fold.fed_ft / fold[personal],
            "NFB": fold[local] / fold[best_fed],
        }
        ratios = {
            name: values.groupby(level="ba_id").mean() for name, values in fold_ratios.items()
        }
        for ba in part.index:
            per_ba_ratios.append(
                {
                    "ba_id": ba,
                    "k": k,
                    "local_best": local,
                    "best_personalized": personal,
                    "best_federated": best_fed,
                    **{name: float(values.loc[ba]) for name, values in ratios.items()},
                }
            )
        for name, values in ratios.items():
            summary = ba_bootstrap(values)
            summary.update(
                {
                    "k": k,
                    "quantity": name,
                    "local_best": local,
                    "best_personalized": personal,
                    "best_federated": best_fed,
                    "harm_share": float((values > 1.02).mean())
                    if name == "FC"
                    else float((values < 0.98).mean()),
                }
            )
            rows.append(summary)
        for arm in part.columns:
            values = (fold[arm] / fold[local]).groupby(level="ba_id").mean()
            rows.append(
                {
                    "k": k,
                    "quantity": f"{arm}/local_best",
                    **ba_bootstrap(values),
                    "harm_share": float((values > 1.02).mean()),
                    "local_best": local,
                }
            )
        if k in (30, 90):
            hypotheses.append(
                {
                    "hypothesis": f"H2@{k}",
                    "p_raw_descriptive": float(
                        wilcoxon(np.log(ratios["NFB"]), alternative="greater").pvalue
                    ),
                }
            )
    ratio_frame = pd.DataFrame(per_ba_ratios)
    ratio_frame.to_csv(folder / "per_ba_ratios.csv", index=False)
    characteristics(folder, frame, ratio_frame, leakage)
    fc = by_origin.fed_ft / by_origin.pool_ft
    fc_ba = fc.groupby(level="ba_id").mean()
    hypotheses.append(
        {
            "hypothesis": "H3",
            "p_raw_descriptive": float(wilcoxon(np.log(fc_ba / 1.05), alternative="less").pvalue),
        }
    )
    original_secondary = []
    fixed_ratios = (by_origin.fed_ft / by_origin.local_lgbm).groupby(level=["ba_id", "k"]).mean()
    for k in (30, 90):
        values = fixed_ratios.xs(k, level="k")
        interval = ba_bootstrap(values)
        harmed = int((values > 1.0).sum())
        original_secondary.append(
            {
                "k": k,
                "quantity": "fed_ft/local_lgbm",
                **interval,
                "any_error_harmed_BAs": harmed,
                "v4_diagnostic_pass": interval["median"] <= 0.95
                and interval["ci_upper"] < 1.0
                and harmed <= 4,
                "note": (
                    "Original fixed-arm v4 criterion; descriptive secondary "
                    "after latest CS.4 amendment"
                ),
            }
        )
    pd.DataFrame(original_secondary).to_csv(folder / "v4_original_secondary.csv", index=False)
    leakage_table = pd.read_csv(leakage / "tables/per_ba.csv")
    primary = leakage_table[
        (leakage_table.cell == "dfout_wfcst") & (leakage_table.screen == "all")
    ].pivot(index="ba_id", columns="arm", values="nmae")
    if len(primary) != 20:
        raise ValueError("H1 requires the complete primary leakage cell")
    h1_local = (
        "local" if primary.local.median() < 0.98 * primary.local_lgbm.median() else "local_lgbm"
    )
    h1_ratio = primary.ditto / primary[h1_local]
    hypotheses.insert(
        0,
        {
            "hypothesis": "H1",
            "p_raw_descriptive": float(wilcoxon(np.log(h1_ratio), alternative="less").pvalue),
            "local_best": h1_local,
            **ba_bootstrap(h1_ratio),
            "harm_share": float((h1_ratio > 1.0).mean()),
            "harm_share_gt2pct": float((h1_ratio > 1.02).mean()),
        },
    )
    p = holm([row["p_raw_descriptive"] for row in hypotheses])
    for index, row in enumerate(hypotheses):
        row.update(
            {
                "p_holm_descriptive": float(p[index]),
                "family_size": 4,
                "note": "Validation selection data; descriptive only, no confirmatory inference",
            }
        )
    pd.DataFrame(rows).to_csv(folder / "decomposition.csv", index=False)
    timing = frame.copy()
    timing["continuing_donor_bytes"] = timing.continuing_donor_bytes.fillna(0).astype("int64")
    donor_rows, donor_seconds, raw_rows = [], [], []
    for row in timing.itertuples():
        family = (
            "pool"
            if row.arm.startswith("pool_")
            else "fed"
            if row.arm in {"fed_zs", "fed_ft", "fed_prox_ft", "ditto_join", "avg_local_fed"}
            else None
        )
        info = banks[(row.ba_id, row.onboarding, row.seed, family)] if family else None
        donor_rows.append(info["donor_rows"] if info else 0)
        donor_seconds.append(info["fit_seconds_this_run"] if info else 0.0)
        raw_rows.append(info["donor_rows"] if family == "pool" else 0)
    timing["donor_training_rows"] = donor_rows
    timing["shared_donor_pretraining_seconds"] = donor_seconds
    timing["centralized_raw_rows"] = raw_rows
    component_times = frame.pivot(
        index=["ba_id", "k", "onboarding", "seed"], columns="arm", values="seconds"
    )
    timing["required_component_seconds"] = [
        float(
            component_times.loc[
                (row.ba_id, row.k, row.onboarding, row.seed), ["local_lgbm", "fed_ft"]
            ].sum()
        )
        if row.arm == "avg_local_fed"
        else 0.0
        for row in timing.itertuples()
    ]
    timing["inclusive_adaptation_seconds"] = timing.seconds + timing.required_component_seconds
    timing[
        [
            "ba_id",
            "k",
            "onboarding",
            "seed",
            "arm",
            "seconds",
            "required_component_seconds",
            "inclusive_adaptation_seconds",
            "pretraining_bytes",
            "onboarding_bytes",
            "continuing_donor_bytes",
            "donor_training_rows",
            "shared_donor_pretraining_seconds",
            "centralized_raw_rows",
            "centralized_raw_bytes",
        ]
    ].to_csv(folder / "bytes.csv", index=False)
    (folder / "frozen_choices.json").write_text(
        json.dumps(
            {
                "local_best": local,
                "choices_by_k": choices,
                "hypotheses_descriptive": hypotheses,
                "original_v4_secondary": original_secondary,
                "fc_pooled_over_k": ba_bootstrap(fc_ba),
                "h3_aggregation": "mean within BA across k, then paired BA inference",
                "ratio_aggregation": (
                    "Mean nMAE over seeds within BA/k/onboarding/arm; form paired ratios at "
                    "each onboarding; mean ratios within BA across onboarding dates; "
                    "median and bootstrap across BAs"
                ),
                "selected_arm_fit_and_inference_seconds": float(frame.seconds.sum()),
                "all_unique_adaptation_variant_seconds_including_selection": sum(
                    json.loads(path.read_text())["seconds"]
                    for path in folder.glob("*/*/seed*/k*/*/*/metrics.json")
                )
                + float(frame.loc[frame.arm == "avg_local_fed", "seconds"].sum()),
                "all_unique_donor_fit_seconds_including_selection": sum(
                    json.loads(path.read_text())["fit_seconds_this_run"]
                    for path in (folder.parent / "cache").glob("*/manifest.json")
                ),
                "gate_unique_donor_fit_seconds": sum(
                    json.loads(path.read_text())["fit_seconds_this_run"]
                    for path in (ROOT / "outputs/cold_start_gate/cache").glob("*/manifest.json")
                ),
                "gate_adaptation_fit_inference_seconds": float(
                    read_metrics(ROOT / "outputs/cold_start_gate/val", "gate.json").seconds.sum()
                ),
                "compute_accounting": (
                    "Sum of measured task seconds, not elapsed wall time; "
                    "cached fits counted once. Selected-arm times are a subset of the "
                    "all-variant times; do not add them twice. Model payload bytes are "
                    "computed, not metered network transfers."
                ),
            },
            indent=2,
        )
    )
    print(grouped.groupby(["k", "arm"]).nmae.median().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "outputs/cold_start/val")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--leakage", type=Path, default=ROOT / "outputs/leakage")
    args = parser.parse_args()
    if args.select:
        select(args.folder)
    elif args.gate:
        gate(args.folder)
    else:
        analyze(args.folder, args.leakage)
