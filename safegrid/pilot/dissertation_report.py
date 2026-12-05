"""Build a reviewable advisor dossier directly from the preserved control outputs."""

from __future__ import annotations

import base64
import html
import importlib.util
import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from safegrid.pilot.dissertation_controls import bootstrap


def clean_text(value):
    value = re.sub(r"\b([A-Za-z]+)(?=\d)", r"\1 ", str(value))
    value = re.sub(r"\b(\d+)(?=[A-Za-z])", r"\1 ", value)
    value = re.sub(r":(?=\S)", ": ", value)
    return value.encode("ascii", errors="replace").decode("ascii")


def forecast_analysis(root, out, dest):
    daily = pd.read_parquet(out / "policy_daily.parquet")
    effects = pd.read_csv(out / "paired_policy_effects.csv")
    support = pd.read_csv(out / "matched_support.csv")
    replication = pd.read_csv(out / "replication_summary.csv")
    summary = pd.read_csv(out / "policy_summary.csv")
    calibration = pd.read_csv(out / "calibration_transport_summary.csv")
    for name in [
        "replication_summary.csv",
        "policy_summary.csv",
        "policy_by_ba.csv",
        "paired_policy_effects.csv",
        "matched_support.csv",
        "gfs_availability.csv",
        "issuance_join_audit.csv",
        "calibration_transport_summary.csv",
        "calibration_transport_by_ba.csv",
        "policy_freeze.json",
        "receipt_control_results.json",
        "legacy_cached_issuance_audit.json",
        "ood_shape_summary.csv",
        "ood_shape_design.json",
        "selector_seed_stability.csv",
        "selector_seed_design.json",
        "verified_frozen_inputs.json",
        "receipt_public_fixture.json",
        "execution_notes.json",
        "direct_quantile_design.json",
        "direct_quantile_training.json",
        "direct_quantile_summary.csv",
        "simple_selector_summary.csv",
        "simple_selector_design.json",
        "sensitivity_ablation_identity.json",
        "newer_run_summary.csv",
        "newer_run_design.json",
        "newer_run_availability.csv",
        "newer_run_offsets.json",
        "source_header_spot_checks.json",
        "dataset_source_verification.json",
        "lint_validation.json",
        "pytest_final.xml",
        "gpu_neural_design.json",
        "gpu_control_verification.json",
        "gpu_neural_summary.csv",
        "gpu_neural_effects.csv",
        "gpu_neural_offsets.json",
        "input_quality_audit.json",
        "input_quality_candidates.csv",
        "input_quality_raw_source_rows.csv",
        "input_quality_normalizer_sensitivity.csv",
        "input_quality_sensitivity.csv",
    ]:
        shutil.copyfile(out / name, dest / name)
    intervention = (
        daily.groupby(["scenario", "policy"])
        .agg(
            days=("action", "size"),
            intervention_pct=("action", lambda v: (v != "fresh").mean() * 100),
        )
        .reset_index()
    )
    intervention.to_csv(dest / "intervention_rates.csv", index=False)
    summary.groupby("policy").mean_loss_pct.mean().to_csv(
        dest / "uniform_cell_average_diagnostic.csv"
    )
    by_ba = daily.groupby(["scenario", "policy", "ba_id"]).loss_pct.mean()
    by_ba.groupby(["scenario", "policy"]).median().to_csv(dest / "median_ba_loss_pct.csv")
    support.assign(year=support.local_day.str[:4]).groupby(["year", "ba_id"]).agg(
        candidate_days=("usable", "size"), included_days=("usable", "sum")
    ).to_csv(dest / "coverage_by_ba.csv")
    harm = []
    for scenario, group in daily.groupby("scenario"):
        pivot = group.pivot(index=["ba_id", "local_day"], columns="policy", values="loss_pct")
        for baseline in [
            "always_cached",
            "receipt_fixed_fallback",
            "equal_information_selector",
            "provenance_blind_robust",
        ]:
            delta = pivot.coupled_gate - pivot[baseline]
            harm.append(
                {
                    "scenario": scenario,
                    "baseline": baseline,
                    "harm_share_ba_days": (delta > 0).mean(),
                    "harm_share_bas": (delta.groupby(level="ba_id").mean() > 0).mean(),
                    "mean_delta_pct_points": delta.mean(),
                }
            )
    pd.DataFrame(harm).to_csv(dest / "harm_shares.csv", index=False)
    # A hypothetical mixture, not an estimated real attack frequency.
    mixtures = []
    for mode in calibration["mode"].unique():
        group = calibration[(calibration["mode"] == mode) & (calibration.under_penalty == 5)]
        pivot = group.pivot(index="scenario", columns="policy", values="mean_loss_pct")
        for scenario in ["fresh_neg2", "persistent_neg2", "policy_aware_gate"]:
            for rate in [0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]:
                for policy in [
                    "always_cached",
                    "receipt_fixed_fallback",
                    "equal_information_selector",
                    "provenance_blind_robust",
                    "coupled_gate",
                ]:
                    mixtures.append(
                        {
                            "mode": mode,
                            "attack": scenario,
                            "hypothetical_attack_fraction": rate,
                            "policy": policy,
                            "expected_loss_pct": (1 - rate) * pivot.loc["clean", policy]
                            + rate * pivot.loc[scenario, policy],
                        }
                    )
    pd.DataFrame(mixtures).to_csv(dest / "attack_frequency_sensitivity.csv", index=False)
    # Original pilot inference under a more conservative window bootstrap.
    rep = pd.read_parquet(out / "replication_daily.parquet")
    original_ci = []
    for scenario, group in rep.groupby("scenario"):
        for block in [1, 5, 10]:
            original_ci.append(
                {
                    "scenario": scenario,
                    "block_days": block,
                    **bootstrap(group.delta_loss_load_pct, group.local_day, block),
                }
            )
    pd.DataFrame(original_ci).to_csv(dest / "replication_block_intervals.csv", index=False)
    direct = pd.read_parquet(out / "direct_quantile_daily.parquet")
    direct_effects = []
    for (tau, under, mode), group in direct.groupby(["tau", "under_penalty", "mode"]):
        pivot = group.pivot(index=["ba_id", "local_day"], columns="arm", values="loss_pct")
        for arm in ["cached", "fresh_neg2", "cached_neg2", "fresh_pos2", "none"]:
            delta = pivot[arm] - pivot.fresh
            direct_effects.append(
                {
                    "tau": tau,
                    "under_penalty": under,
                    "mode": mode,
                    "arm": arm,
                    **bootstrap(delta.to_numpy(), pivot.index.get_level_values("local_day"), 10),
                }
            )
    pd.DataFrame(direct_effects).to_csv(dest / "direct_quantile_effects.csv", index=False)
    newer = pd.read_parquet(out / "newer_run_daily.parquet")
    newer_effects = []
    for (model, calibration_mode), group in newer.groupby(["model", "calibration"]):
        pivot = group.pivot(index=["ba_id", "local_day"], columns="arm", values="loss_pct")
        for arm in ["nominal12", "newer00_neg2", "newer00_pos2", "none"]:
            delta = pivot[arm] - pivot.newer00
            newer_effects.append(
                {
                    "model": model,
                    "calibration": calibration_mode,
                    "arm": arm,
                    "reference": "newer00",
                    **bootstrap(delta.to_numpy(), pivot.index.get_level_values("local_day"), 10),
                }
            )
    newer_effects = pd.DataFrame(newer_effects)
    newer_effects.to_csv(dest / "newer_run_paired_effects.csv", index=False)
    main = summary[
        summary.scenario.isin(["clean", "fresh_neg2", "persistent_neg2", "policy_aware_gate"])
        & summary.policy.isin(
            [
                "always_fresh",
                "always_cached",
                "coupled_gate",
                "equal_information_selector",
                "provenance_blind_robust",
            ]
        )
    ]
    table = main.pivot(index="policy", columns="scenario", values="mean_loss_pct").reindex(
        [
            "always_fresh",
            "always_cached",
            "coupled_gate",
            "equal_information_selector",
            "provenance_blind_robust",
        ]
    )
    table.to_csv(dest / "advisor_forecast_table.csv")
    pivot = daily.pivot(
        index=["ba_id", "local_day", "scenario"], columns="policy", values="loss_pct"
    )
    identity = json.loads((out / "sensitivity_ablation_identity.json").read_text())
    identical = identity["different_actions_exposed"] == 0
    return {
        "daily": daily,
        "effects": effects,
        "support": support,
        "replication": replication,
        "summary": summary,
        "calibration": calibration,
        "table": table,
        "identical_ablation": identical,
        "newer_effects": newer_effects,
    }


def scheduling_analysis(out, dest):
    refined_path = out / "uc_daily_refined.parquet"
    if not refined_path.exists():
        raise ValueError("Complete numerical refinement before finalizing the scheduling report")
    uc = pd.read_parquet(refined_path)
    refinement = json.loads((out / "uc_refinement_summary.json").read_text())
    shutil.copyfile(out / "uc_refinement_summary.json", dest / "uc_refinement_summary.json")
    if not uc.realized_has_solution.fillna(False).all():
        raise ValueError(
            "Some UC cells have no realized feasible solution; report missing cells explicitly before finalizing"
        )
    oracle = uc[uc.policy.eq("perfect_foresight_comparator")].set_index(
        ["ba_id", "local_day", "scenario"]
    )
    uc = uc.join(
        oracle[["realized_objective", "plan_lower_bound"]],
        on=["ba_id", "local_day", "scenario"],
        rsuffix="_foresight",
    )
    uc["regret_lower_bound"] = np.maximum(
        0, uc.realized_objective - uc.realized_objective_foresight
    )
    uc["regret_upper_bound"] = np.maximum(0, uc.realized_objective - uc.plan_lower_bound_foresight)
    uc["relative_to_feasible_foresight_pct"] = 100 * (
        uc.realized_objective / uc.realized_objective_foresight - 1
    )
    uc.to_parquet(dest / "scheduling_daily_with_bounds.parquet", index=False)
    summary = (
        uc.groupby(["scenario", "policy"])
        .agg(
            days=("job_key", "size"),
            mean_simulated_cost=("realized_objective", "mean"),
            mean_shed_mwh=("realized_shed_mwh", "mean"),
            mean_reserve_short_mwh=("realized_reserve_short_mwh", "mean"),
            mean_regret_lb=("regret_lower_bound", "mean"),
            mean_regret_ub=("regret_upper_bound", "mean"),
            mean_relative_to_feasible_foresight_pct=("relative_to_feasible_foresight_pct", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(dest / "scheduling_summary.csv", index=False)
    unique = uc.drop_duplicates("job_key")
    policy_unique = uc[~uc.policy.eq("perfect_foresight_comparator")].drop_duplicates("job_key")
    oracle_unique = uc[uc.policy.eq("perfect_foresight_comparator")].drop_duplicates("job_key")
    quality = {
        "unique_jobs": len(unique),
        "policy_cells": len(uc),
        "ba_days": uc[["ba_id", "local_day"]].drop_duplicates().shape[0],
        "max_constraint_violation": float(
            max(
                unique.plan_max_constraint_violation.max(),
                unique.realized_max_constraint_violation.max(),
            )
        ),
        "plan_gap_median": float(unique.plan_gap_fraction.median()),
        "plan_gap_max": float(unique.plan_gap_fraction.max()),
        "plan_above_2pct_gap": int((unique.plan_gap_fraction > 0.020001).sum()),
        "forecast_policy_unique_jobs": len(policy_unique),
        "forecast_policy_above_2pct_gap": int((policy_unique.plan_gap_fraction > 0.020001).sum()),
        "foresight_comparator_unique_jobs": len(oracle_unique),
        "foresight_comparator_above_2pct_gap": int(
            (oracle_unique.plan_gap_fraction > 0.020001).sum()
        ),
        "realized_gap_max": float(unique.realized_gap_fraction.max()),
        "selected_record_solver_hours": float(
            (unique.plan_seconds.sum() + unique.realized_seconds.sum()) / 3600
        ),
        "refinement": refinement,
        "plan_status_counts": unique.plan_status.value_counts().to_dict(),
        "max_binary_rounding_error": float(unique.max_binary_rounding_error.max()),
        "warning": "Finite-budget commitment policies; objective gaps are reported. This is not a claim of exact global commitment optimality.",
    }
    attempts = []
    for folder in [out / "uc_jobs", out / "uc_jobs_warmstart_v2"]:
        for path in folder.glob("*.json"):
            record = json.loads(path.read_text())
            attempts.append(
                {
                    "stage": folder.name,
                    "job": path.stem,
                    "worker_elapsed_seconds": record.get("seconds", 0.0),
                    "solver_seconds": sum(
                        record.get(k, {}).get("seconds", 0.0) for k in ["planned", "realized"]
                    ),
                }
            )
    for path in (out / "uc_refinement").glob("budget_*/*.json"):
        record = json.loads(path.read_text())["attempt"]
        attempts.append(
            {
                "stage": path.parent.name,
                "job": path.stem,
                "worker_elapsed_seconds": record.get("seconds", 0.0),
                "solver_seconds": sum(
                    record.get(k, {}).get("seconds", 0.0) for k in ["planned", "realized"]
                ),
            }
        )
    for path in (out / "uc_refinement/warm_start_bank").glob("*.json"):
        record = json.loads(path.read_text())
        attempts.append(
            {
                "stage": "benchmark_only_warm_bank",
                "job": path.stem,
                "worker_elapsed_seconds": None,
                "solver_seconds": record["planned"]["seconds"],
            }
        )
    attempts = pd.DataFrame(attempts)
    attempts.to_csv(dest / "scheduling_compute_attempts.csv", index=False)
    quality["all_recorded_attempt_solver_hours"] = float(attempts.solver_seconds.sum() / 3600)
    quality["compute_scope"] = (
        "Includes retained cold screening, warm screening, refinement and warm-bank solves; worker/solver time is not wall-clock time. Reference warm-start preparation and test smoke solves are not included."
    )
    (dest / "scheduling_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    effects = []
    for scenario, group in uc[~uc.policy.eq("perfect_foresight_comparator")].groupby("scenario"):
        pivot = group.pivot(
            index=["ba_id", "local_day"], columns="policy", values="realized_objective"
        )
        for baseline in [
            "always_cached",
            "receipt_fixed_fallback",
            "equal_information_selector",
            "provenance_blind_robust",
        ]:
            delta = 100 * (pivot.coupled_gate / pivot[baseline] - 1)
            # Cluster the three selected days of each seasonal window together.
            windows = pd.to_datetime(pivot.index.get_level_values("local_day")).strftime("%Y-%m")
            sums = (
                pd.DataFrame({"window": windows, "delta": delta.to_numpy()})
                .groupby("window")
                .delta.agg(["sum", "count"])
            )
            idx = np.random.default_rng(20261204).integers(0, len(sums), size=(2000, len(sums)))
            samples = sums["sum"].to_numpy()[idx].sum(axis=1) / sums["count"].to_numpy()[idx].sum(
                axis=1
            )
            effects.append(
                {
                    "scenario": scenario,
                    "baseline": baseline,
                    "mean_paired_cost_delta_pct": float(delta.mean()),
                    "lo": float(np.quantile(samples, 0.025)),
                    "hi": float(np.quantile(samples, 0.975)),
                    "calendar_window_clusters": len(sums),
                    "harm_share_ba_days": float((delta > 0).mean()),
                }
            )
    effects = pd.DataFrame(effects)
    effects.to_csv(dest / "scheduling_paired_effects.csv", index=False)
    return {"data": uc, "summary": summary, "quality": quality, "effects": effects}


def charts(analysis, scheduling, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    table = analysis["table"][["clean", "fresh_neg2", "persistent_neg2", "policy_aware_gate"]]
    fig, ax = plt.subplots(figsize=(9, 4.4), constrained_layout=True)
    table.T.plot.bar(ax=ax, rot=0, width=0.8)
    ax.set_ylabel("Asymmetric forecast loss / fixed 2024 daily load (%)")
    ax.set_xlabel("")
    ax.set_xticklabels(["Clean", "Fresh -2C", "Persistent -2C", "Policy-aware attack"])
    ax.legend(
        ["Fresh", "Cached", "Coupled gate", "Same-info selector", "Robust envelope"],
        ncols=2,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.23),
    )
    fig.savefig(dest / "forecast_controls.png", dpi=180)
    plt.close(fig)
    chosen = scheduling["effects"][scheduling["effects"].baseline.eq("equal_information_selector")]
    fig, ax = plt.subplots(figsize=(8.5, 4.5), constrained_layout=True)
    pos = np.arange(len(chosen))
    ax.hlines(pos, chosen.lo, chosen.hi, color="#174d69")
    ax.plot(chosen.mean_paired_cost_delta_pct, pos, "o", color="#174d69")
    ax.axvline(0, color="gray", lw=1)
    scenario_labels = {
        "clean": "Clean",
        "fresh_neg2": "Fresh -2C",
        "persistent_neg2": "Persistent -2C",
        "both_products_neg2": "Both products -2C",
        "adaptive_direction": "Model-aware direction",
        "withheld": "Withholding",
        "policy_aware_gate": "Gate-aware attack",
        "policy_aware_selector": "Selector-aware attack",
    }
    ax.set_yticks(pos, [scenario_labels[v] for v in chosen.scenario])
    ax.set_xlabel("Gate minus same-info selector: paired simulated cost change (%)")
    ax.set_title("Simulated costs: seasonal-window bootstrap intervals")
    fig.savefig(dest / "scheduling_comparison.png", dpi=180)
    plt.close(fig)


def build_report(root, out, cfg):
    dest = root / "reports/dissertation_pre_meeting_20261204"
    dest.mkdir(parents=True, exist_ok=True)
    a = forecast_analysis(root, out, dest)
    s = scheduling_analysis(out, dest)
    charts(a, s, dest)
    literature = json.loads((root / "docs/dissertation/novelty_controls_20261204.json").read_text())
    frozen = json.loads((out / "policy_freeze.json").read_text())
    legacy = json.loads((out / "legacy_cached_issuance_audit.json").read_text())
    test_path = out / "pytest_final.xml"
    tests = ET.parse(test_path if test_path.exists() else out / "pytest.xml").getroot()[0].attrib
    datasets = [
        (
            "EIA-930 source archive used by existing SAFE-GRID freeze",
            "https://zenodo.org/records/23856424",
            "Version99.0.0 and all ten2022-2026 archive checksums independently checked against public deposit metadata",
        ),
        (
            "HRRR archived forecasts",
            "https://registry.opendata.aws/noaa-hrrr-pds/",
            "Original 12Z and 06Z/00Z forecast points; no realized target-day weather used",
        ),
        (
            "GFS archived forecasts",
            "https://registry.opendata.aws/noaa-gfs-bdp-pds/",
            "12Z, 0.25-degree, forecast-only interpolation across 3h lead points",
        ),
        (
            "Pinned IEEE PES PGLIB-UC RTS-GMLC",
            "https://github.com/power-grid-lib/pglib-uc/tree/39a7f38cf4703de92f0291f0c873c2e98c789301",
            "First24h of 2020-01-27 case; 73 thermal units and 81 renewable profiles",
        ),
        (
            "Public SAFE-GRID source code",
            "https://github.com/manojpammina1/safe-grid",
            "This new experiment dossier has not been uploaded in this task",
        ),
    ]
    support = a["support"]
    exposed = support.local_day.str.startswith(("2025", "2026"))
    kept = support[exposed & support.usable]
    effect = a["effects"][
        (a["effects"].scenario.eq("fresh_neg2"))
        & a["effects"].baseline.eq("equal_information_selector")
        & a["effects"].block_days.eq(10)
    ].iloc[0]
    parts = []

    def para(text):
        parts.append("<p>" + html.escape(clean_text(text)) + "</p>")

    def heading(text):
        parts.append("<h2>" + html.escape(text) + "</h2>")

    def table(frame):
        parts.append(
            frame.to_html(index=True, float_format=lambda x: f"{x:.4f}", border=0, escape=True)
        )

    parts.append(
        '<!doctype html><html><head><meta charset="utf-8"><title>SAFE-GRID pre-meeting evidence</title><style>body{max-width:1180px;margin:40px auto;padding:0 24px;font:16px/1.55 Arial;color:#183243}h1,h2{color:#123c55}h2{margin-top:38px;border-top:1px solid #cbd9de;padding-top:18px}table{border-collapse:collapse;font-size:12px;display:block;overflow:auto}th,td{padding:7px 10px;border:1px solid #cedbe0;text-align:left}th{background:#eaf1f4}img{max-width:100%}.lead{font-size:20px;font-weight:bold}code{overflow-wrap:anywhere}@media print{body{font-size:10pt}h2{break-after:avoid}table{font-size:8pt}}</style></head><body>'
    )
    parts.append(
        "<h1>Safe-Grid: pre-meeting experiment review</h1><p>Manoj Pammina | Exploratory controls initiated 4 December 2026</p>"
    )
    para(
        "Recommendation: narrow the pitch and resolve the newly traced input-quality defects. The coupled gate has not established an incremental contribution over the equally informed selector and robust reference. Present an open research question and negative controls, not a completed novel defense or a publication-cleared benchmark."
    )
    heading("1. What was completed")
    para(
        f"The original 1,194 BA-day / 28,656-hour calibrated pilot was reproduced exactly. New matched-issuance controls retain {len(kept):,} exposed BA-days ({len(kept) * 24:,} hours) across {kept.ba_id.nunique()} BAs; 60 BA-days are excluded because the intended cached 06Z forecast does not cover all24h. Development retains 756 BA-days in 2024. We fetched 4,980 public NOAA fields: 1,100 GFS, 1,080 HRRR06 and 2,800 newer HRRR00 fields, with zero final fetch failures. Nine policies face16 scenario cells, including two defense-aware attacks. The separate calibration analysis contains979,776 policy/day/scenario/calibration records. Scheduling evaluates {s['quality']['ba_days']} BA-days with {s['quality']['unique_jobs']:,} unique commitment/redispatch jobs representing {s['quality']['policy_cells']:,} policy/scenario cells."
    )
    para(
        f"Test suite: {tests['tests']} tests, {tests['failures']} failures, {tests['errors']} errors, {tests['skipped']} skipped. Two existing horizon-test NumPy warnings were observed. Existing34 results files and the original preregistration are checked separately for preservation."
    )
    lint = json.loads((out / "lint_validation.json").read_text())
    para(
        f"New experiment-code lint findings: {lint['new_control_findings']}. "
        f"The repository-wide check reports {lint['repository_wide_findings']} findings "
        f"across {lint['repository_wide_affected_files']} unchanged files; their contents "
        "match the starting HEAD. They are retained in ruff_repository.json, not silently "
        "fixed or presented as a clean repository-wide check."
    )
    para("Included BA identifiers: " + ", ".join(sorted(kept.ba_id.unique())) + ".")
    heading("2. Original pilot reproduction and corrections")
    table(a["replication"].set_index("scenario"))
    para(
        f"The old cached join selected an older issuance for {legacy['selected_older_issuance']:,} inputs and a newer issuance for {legacy['selected_newer_issuance']} inputs; {legacy['missing_before_fill']} more were terminal-filled. None of the selected issue times was after its deadline. However, issue time alone does not establish delivery, and the stale cache retained no archive LastModified receipts. The primary new analysis joins issuance day plus valid UTC instant and performs no terminal fill. Overall,1,713 old cached values change or become missing. The original 00Z result remains a horizon-confounded diagnostic, not pure staleness evidence."
    )
    para(
        "The old region classifier treated fixed-standard-time zones as Mountain/Pacific. That regional aggregation is not used here. The original 'consequential day' rule also mixed a loss threshold with3% exceedances; it is not a physical outage or security incident rate. Weighted-MWh loss is a forecast-error penalty, not energy actually lost. Non-significance for the old six-hour comparison is not an equivalence test. Calibration non-transport is observed, but its cause is not proven to be load shift."
    )
    original_intervals = pd.read_csv(dest / "replication_block_intervals.csv")
    table(original_intervals[original_intervals.block_days.eq(10)].set_index("scenario"))
    para(
        "Preserving all BAs together and resampling the six seasonal windows changes "
        "uncertainty even before the stronger model/source controls: the original -2C "
        "effect is+1.362 points with interval[-0.079,+2.794], and weather removal is+2.074 "
        "with interval[-0.395,+4.698]. Their earlier narrower intervals do not survive "
        "this dependence treatment. Six clusters are a weak basis for general inference; "
        "these are descriptive, exploratory sensitivity intervals."
    )
    heading("3. Matched-information defense comparison")
    para(
        "Entries below are mean asymmetric forecast loss divided by each BA's fixed2024 mean daily actual load, in percent. Smaller is better. Differences between entries are percentage points of this normalized proxy; they are not percentage reductions in utility operating cost."
    )
    para(
        "Intervals use2,000 percentile bootstrap resamples at nominal95% coverage. "
        "The conservative primary resampling keeps all BAs together within each of "
        "the six seasonal windows. These exploratory intervals are unadjusted for "
        "multiple comparisons and cannot replace an untouched confirmatory sample."
    )
    table(a["table"])
    parts.append('<img src="forecast_controls.png" alt="Matched forecast control comparison">')
    para(
        f"For fresh -2C poisoning, gate minus same-information selector is {effect['mean']:+.3f} percentage points, with a10-day-window bootstrap interval [{effect['lo']:+.3f}, {effect['hi']:+.3f}]. The six seasonal windows are the conservative resampling units; these exploratory intervals are not a future confirmatory result. Coupled and evidence-only actions and loss outputs are identical across all exposed evaluation cells: {a['identical_ablation']}. Five development actions differ, so this is an observed evaluation result, not a proof of universal equivalence. The tested sensitivity condition contributes no demonstrated evaluation benefit. This rejects the tested prototype's superiority, not every possible evidence/decision policy."
    )
    para(
        "Policies: fresh, cached, weather-free, receipt-based fixed fallback, robust envelope, same-information ExtraTrees selector, coupled gate, evidence-only ablation and sensitivity-only ablation. Every policy sees the same feasible action bank and validity conditions. Candidate actions are current weather, cached weather, weather-free, cached/weather-free50:50 hedge and an asymmetric minimax forecast envelope. The robust envelope is a simple reference, not a reproduction of the published adaptive-robust algorithms."
    )
    para(
        "An additional selector with no fitted policy parameters chooses the current or cached "
        "trajectory with smaller average discrepancy to the same GFS reference. It "
        "uses the same availability conditions and no target labels. This is another "
        "off-the-shelf alternative to attributing novelty to a thresholded consistency rule."
    )
    table(pd.read_csv(out / "simple_selector_summary.csv").set_index("scenario"))
    para(
        "Fitting uses the January/April/July2024 windows and tuning uses October2024. Both the generic selector and gate use the same16 pre-deadline feature summaries. Gate sensitivity is a forecast-trajectory difference, not a unit-commitment sensitivity measure. Six gate candidates and two200-tree ExtraTrees candidates are tried; compute budgets and model capacities differ and are disclosed. No2025/26 targets enter policy fitting or tuning. The original calibration uses all2024, so October is development data, not a wholly independent validation set."
    )
    stability = pd.read_csv(out / "selector_seed_stability.csv")
    table(stability.groupby("scenario").loss_pct.agg(["min", "max", "mean"]))
    para(
        "All five consecutive ExtraTrees seeds are reported using the fixed2024-selected "
        "leaf size; none is selected on exposed outcomes. Existing attack payloads stay "
        "fixed, so these are selector stability checks rather than reoptimized attacks "
        "against each seed. The frozen LightGBM forecaster itself remains seed0."
    )
    heading("4. Threat model and cryptographic replay")
    para(
        "The source or input channel may submit a validly signed false value, suppress the newest run, replay an old version as current, or poison both current and cached versions. Fresh-only +/-2C and +/-4C coherent peak-hour perturbations recompute temperature-derived degree-hour features. Persistent -2C affects both HRRR versions; a common-product control also biases the GFS reference. The defense-aware attacker searches nine coherent offsets within +/-2C and minimizes the defended predicted mean schedule without reading actual demand. It is a bounded, model-aware search, not the strongest possible UC-cost or arbitrary hourly attacker."
    )
    para(
        "Both weather products use one location per BA, not territory-wide weather. "
        "Natural model disagreement, spatial mismatch and producer error can resemble "
        "poisoning. There are no verified attack labels, live SCADA traces, training "
        "poisoning tests or deployed protection in this study."
    )
    para(
        "Demand lags inherit the original one-hour publication-delay assumption. "
        "Archived EIA values do not reconstruct first-published historical vintages. "
        "A prospective provenance study must preserve both weather and demand-input "
        "versions. The selected pilot days all have24 target hours; DST-length days "
        "are not validated by this new scheduling pilot. 'Clean' means unmodified "
        "archived input, not certified attack-free ground truth."
    )
    para(
        "Real Ed25519 replay tests reject changed bytes, forged receiver signatures, late receipts and an old version relabeled current. Validly signed false content passes. A deliberately declared cached fallback is allowed. These are synthetic test keys and receipts, not NOAA signatures, independent timestamp-service receipts or evidence of historical delivery. The implementation is a test harness, not a complete TUF implementation or production receipt service. Trusted receiver key, clock and pinned version state are assumptions."
    )
    para(
        "The cryptographic replay fixture is separate from the forecast-policy experiment. "
        "Policy availability and rejection flags are controlled scenario inputs, not the "
        "output of an end-to-end signed NOAA ingestion service. Cryptographic correctness "
        "of this fixture does not certify the experimental weather data or historical arrival."
    )
    table(
        pd.DataFrame(
            json.loads((out / "receipt_control_results.json").read_text())["tests"]
        ).set_index("case")
    )
    para(
        "Missing and maliciously withheld inputs produce identical feature vectors and decisions. A decision rule cannot infer an unobserved cause from identical observations: if two worlds produce the same observation, the same deterministic rule takes the same action; a randomized rule has the same action distribution. The useful objective is harm-aware response, not guaranteed attack attribution."
    )
    para(
        "Six additional perturbation-shape/reference-channel controls use the already-frozen "
        "models and policies: peak-hour ramp, triangular bias, daylong bias, persistent ramp, "
        "and positive/negative GFS-only bias. These patterns were absent from selector fitting. "
        "They were added after the initial comparison and are explicitly exploratory; they "
        "are not a fresh temporal holdout. The daylong attack has a larger total perturbation "
        "budget than the peak-hour controls. Eight policies generate 54,432 additional records."
    )
    ood = pd.read_csv(out / "ood_shape_summary.csv")
    table(
        ood[
            ood.policy.isin(
                ["coupled_gate", "equal_information_selector", "provenance_blind_robust"]
            )
        ].pivot(index="policy", columns="scenario", values="mean_loss_pct")
    )
    heading("5. Calibration and attack-frequency sensitivity")
    subset = a["calibration"][
        (a["calibration"].under_penalty == 5)
        & a["calibration"].scenario.isin(["clean", "fresh_neg2", "persistent_neg2"])
        & a["calibration"].policy.isin(
            ["coupled_gate", "equal_information_selector", "provenance_blind_robust"]
        )
    ]
    table(
        subset.set_index(["mode", "scenario", "policy"])[
            ["mean_loss_pct", "coverage_pct", "sf5_per100days"]
        ]
    )
    para(
        "Both global-per-BA and BA-month quantile offsets use2024 only. Policies/actions remain fixed during the calibration sensitivity analysis. Under/over penalty ratios2:1,5:1 and10:1 are evaluated with their matching2024 quantile offsets; the main robust action definition stays frozen at5:1. Monthly calibration reduces some transport error but is not nominally calibrated on the exposed years. Rankings depend on calibration. Attack-frequency mixtures from0 to100% are hypothetical stress analyses, not estimates of real attack prevalence. This prevents a uniform synthetic attack mix from being presented as field economics."
    )
    direct = pd.read_csv(out / "direct_quantile_summary.csv")
    shown = direct[
        direct.under_penalty.eq(5)
        & (np.isclose(direct.tau, 0.5) | np.isclose(direct.tau, 5 / 6))
        & direct["mode"].eq("direct_recalibrated_2024")
    ]
    table(
        shown.set_index(["tau", "mode", "arm"])[["mean_loss_pct", "coverage_pct", "sf5_per100days"]]
    )
    para(
        "The stronger forecasting-objective control trains160 local LightGBM models at "
        "quantiles0.5,2/3,5/6 and10/11, using registered2022/23 training rows only. "
        "Features,500 trees,31 leaves and seed0 match the original models; only alpha changes. "
        "All40 median refits reproduce the frozen validation predictions exactly. Raw and "
        "2024-residual-recalibrated forecasts are evaluated at penalty ratios2,5 and10. "
        "This is a forecaster control, not a retuned security policy. For the5/6 model with "
        "2024 recalibration, the -2C fresh-feed penalty is about0.935 percentage points of "
        "fixed2024 load, compared with1.474 for the original matched-support median-plus-offset "
        "model. The finite-sample mean remains positive, but its magnitude depends on the forecasting objective; "
        "coverage still transports poorly, and no causal explanation of that failure is proven."
    )
    heading("5b. A genuinely newer pre-deadline forecast source")
    newer = pd.read_csv(out / "newer_run_summary.csv")
    table(
        newer.set_index(["model", "calibration", "arm"])[
            ["days", "mean_loss_pct", "coverage_pct", "sf5_per100days"]
        ]
    )
    para(
        "The original 'fresh12Z' name is protocol-specific, not an operational newest-run "
        "claim. We additionally fetched2,800 HRRR00Z fields on the target UTC dates. All "
        "1,980 development/exposed BA-days had every used archive field timestamp before "
        "the BA deadline, with a minimum2.309-hour margin. This is retrospective archive "
        "evidence, not a historical receiver receipt. The newer control covers all1,194 "
        "original exposed BA-days, including winter Pacific cases excluded by the06Z horizon."
    )
    para(
        "Both the median and directly trained5/6 forecaster are evaluated, using shared "
        "full-2024 calibration and own-source offsets from the same40 development dates. "
        "With the direct5/6 model and own-source calibration, newer00Z clean loss is9.368% "
        "of fixed2024 load and newer00Z -2C loss is10.155%, a0.787-point difference. "
        "All models retain their original HRRR12 training inputs: this is source substitution, "
        "not a source-optimized forecaster. The security gate was not retuned or validated "
        "with this newer action bank. A dissertation must compare against operationally "
        "eligible newer runs, and cannot build its freshness claim around12Z alone."
    )
    strong = a["newer_effects"][
        a["newer_effects"].model.eq("direct_quantile_5over6")
        & a["newer_effects"].calibration.eq("own_source_matched_2024_windows")
        & a["newer_effects"].arm.eq("newer00_neg2")
    ].iloc[0]
    para(
        f"For this strongest control, the paired -2C effect is {strong['mean']:+.3f} "
        f"percentage points with a six-seasonal-window bootstrap interval "
        f"[{strong['lo']:+.3f}, {strong['hi']:+.3f}]. It includes zero. The observed mean "
        "does not establish general harm or a statistically confirmed operational threat. "
        "The small number of windows, exploratory reuse, unadjusted multiple comparisons "
        "and unverified historical receipt assumptions further limit inference. No dates "
        "were added to seek significance. Input-integrity attacks are a known prior-art "
        "motivation; these results do not discover a new vulnerability."
    )
    table(a["newer_effects"].set_index(["model", "calibration", "arm"]))
    heading("5c. GPU replay and frozen neural architecture controls")
    gpu = json.loads((out / "gpu_control_verification.json").read_text())
    para(
        f"The {gpu['device']} (8GB) ran all-BA batched inference using the already-frozen "
        "local and centralized residual MLPs, with weather and weather-free features. "
        "Their original2022/23 fits and2024-selected checkpoints were retained. "
        "Source-specific5/6 offsets use the same40 development dates; five source/bias "
        f"arms produce{gpu['neural_daily_records']:,} daily records on the original1,194 "
        "exposed BA-days. The security gate is not retuned or validated on these neural "
        "action banks. These MSE residual models plus offsets are not directly trained "
        "quantile neural models, or a matched-capacity/budget contest with LightGBM."
    )
    table(pd.read_csv(out / "gpu_neural_summary.csv").set_index(["model", "arm"]))
    table(pd.read_csv(out / "gpu_neural_effects.csv").set_index(["model", "arm"]))
    para(
        "Newer-run -2C mean effects are+1.297 points for local MLP "
        "(interval[+0.045,+2.599]) and+0.912 for centralized MLP "
        "([+0.157,+1.671]). These six-window, unadjusted exploratory comparisons "
        "do not rescue the failed gate or establish a new attack. Effects vary with "
        "forecaster/objective/calibration; the inherited input-quality problem below "
        "further prevents a clean-data generalization claim."
    )
    para(
        f"Independent CUDA float64 scoring verifies{gpu['primary_gpu_replay']['records_verified']:,} "
        f"primary loss/exceedance records, maximum loss discrepancy "
        f"{gpu['primary_gpu_replay']['maximum_loss_difference']:.3g}. Selected-date "
        "neural CPU/CUDA predictions differ by at most0.03125MW. One full-year "
        "validation prediction differs by2MW when a9,971,121MW weekly baseline nearly "
        "cancels the learned residual; even CPU batch layouts differ there. The "
        "initial absolute0.1MW check failed and is disclosed. A scale-aware numerical "
        "guard adds eight float32 ULPs at the baseline/residual scale; it is not a "
        "formal error theorem or a data-quality correction."
    )
    para(
        f"GPU work completed in{gpu['wall_seconds']:.2f} seconds, with "
        f"{gpu['peak_cuda_allocated_bytes'] / 2**20:.1f}MiB peak allocated CUDA memory. "
        "The small inference/replay workload does not require filling8GB. The "
        "unit-commitment solver is CPU-only; recorded optimization attempts consumed "
        f"{s['quality']['all_recorded_attempt_solver_hours']:.2f} solver-worker hours, "
        "not wall-clock hours. No artificial GPU stress workload is part of the research."
    )
    heading("5d. Newly traced source-data defects and sensitivity")
    quality_audit = json.loads((out / "input_quality_audit.json").read_text())
    quality_source = pd.read_csv(out / "input_quality_raw_source_rows.csv")
    para(
        "A post-hoc audit flags demand above three times each BA's training-only99.5th "
        "percentile. This is a heuristic screening rule, not an attack label or proof "
        "that every unflagged record is valid. It finds18 target records:16 training "
        "and2 validation, across NEVP, PACE, SRP, SWPP and TVA. All18 raw values match "
        "the checksum-verified2022-2024 source archives after converting EIA end-of-hour "
        "timestamps to interval starts. Their archived adjusted/imputed values differ."
    )
    table(quality_source[["ba_id", "timestamp", "raw_demand_mw", "adjusted_demand_mw"]])
    para(
        "Examples: TVA2024-12-18 14:00UTC interval has raw9,971,121MW versus adjusted "
        "16,915MW; SWPP2023-06-13 01:00UTC has raw3,621,097MW versus adjusted34,371MW. "
        "The TVA spike propagates into its weekly lag seven days later. A valid hash "
        "establishes byte identity, not physical truth. Adjusted/imputed values are "
        "not certified ground truth or proven pre-deadline information, so they were "
        "not silently substituted. No malicious cause is inferred."
    )
    para(
        "No selected development/exposed pilot row directly triggers this screen in "
        "its target or three lag features. However, frozen weights/scalers and full-year "
        "calibration inherit the historical records. TVA's original mean-load normalizer "
        "is6.02% above the mean with the flagged validation target excluded (NEVP0.16%). Existing "
        "results are reproducible, but a versioned source-quality policy and affected "
        "rebuild/refits are required before a clean-data or submission-readiness claim."
    )
    quality_effects = pd.read_csv(out / "input_quality_sensitivity.csv")
    table(
        quality_effects[
            quality_effects.cell.eq("fresh_neg2")
            | quality_effects.cell.eq("direct_quantile_5over6/own_source_matched_2024_windows")
        ].set_index(["family", "view"])[["bas", "mean", "lo", "hi", "blocks"]]
    )
    para(
        "Excluding all five flagged BAs is a post-hoc sensitivity, not a new primary "
        "cohort: on the remaining15, gate minus selector is+1.488 proxy points "
        "([-0.181,+3.180]), while simulated paired scheduling cost is+23.05% "
        "([+6.26%,+41.44%]). The direct-quantile newer-run -2C effect is+0.637 points "
        "([-0.205,+1.505]). Denominator-only changes leave full-cohort means close, "
        "but neither diagnostic repairs model training. All resampling retains six "
        "seasonal windows. Explicitly superseded audit files are retained and excluded "
        "from this report; the corrected source-hour join has a regression test."
    )
    heading("6. Scheduling simulation and numerical precision")
    para(
        "The pinned IEEE PES PGLIB-UC case has thermal capacity/ramp/startup/shutdown/minimum-up/down constraints, piecewise production and startup costs, and renewable profiles. BA shapes are scaled using2024 mean demand to the benchmark fleet's mean demand. This is a single-bus test fleet, not a BA's actual generators, power flows or market. The first24h renewable profiles are held identical and assumed known. Initial unit state resets daily. Reserve is5% of demand, load-shed penalty10,000, reserve-deficiency penalty1,000 and spill penalty1 per unit/hour; these are stated design assumptions. The second stage fixes commitment/startup decisions and redispatches with perfect knowledge of all24 actual hours, an optimistic recourse approximation."
    )
    para(
        "Calendar days10,15 and19 in each of the six windows were selected before scheduling results. Eight scenario cells are evaluated. Identical action/actual inputs share one solve. Initial screening used the same benchmark warm start,20-second budget and2% target gap. Of3,811 unique jobs,1,118 missed that precision target. These jobs received120-second and, if still necessary,360-second refinement budgets under a common2% gap criterion. A benchmark-only warm-start bank is selected by mean forecast load. The retained incumbent minimizes the planning objective and combines valid lower bounds for the identical problem; actual realized cost never selects a plan. This adaptive precision rule gives unequal compute time, disclosed in scheduling_compute_attempts.csv. Early cold-start attempts and the initial screening are retained separately. A feasible perfect-foresight incumbent and its lower bound give a regret interval; it is not called exact optimal truth."
    )
    para(json.dumps(s["quality"], sort_keys=True))
    scheduling_effect = s["effects"][
        s["effects"].scenario.eq("fresh_neg2")
        & s["effects"].baseline.eq("equal_information_selector")
    ].iloc[0]
    para(
        f"All{s['quality']['forecast_policy_unique_jobs']:,} unique forecast-policy plans "
        "meet the2% planning-gap target. One of340 perfect-foresight comparator jobs "
        "remains at2.783% after the bounded refinement; its wider regret bounds are "
        "retained. The primary policy-to-policy cost comparison does not use that "
        "comparator. For fresh -2C poisoning, the gate's mean paired simulated cost "
        f"change versus the same-information selector is "
        f"{scheduling_effect['mean_paired_cost_delta_pct']:+.2f}% with seasonal-window "
        f"interval[{scheduling_effect['lo']:+.2f}%,{scheduling_effect['hi']:+.2f}%]. "
        "This supports the negative prototype decision on this assumed fleet. It is "
        "a mean of per-day cost ratios, not the ratio of aggregate costs. These "
        "statistical intervals do not account for every alternative feasible near-optimal "
        "commitment, and no repeat-solver or network-transfer guarantee is claimed."
    )
    table(
        s["summary"][
            s["summary"].scenario.isin(["clean", "fresh_neg2", "persistent_neg2"])
            & s["summary"].policy.isin(
                [
                    "always_cached",
                    "receipt_fixed_fallback",
                    "coupled_gate",
                    "equal_information_selector",
                    "provenance_blind_robust",
                ]
            )
        ].set_index(["scenario", "policy"])
    )
    parts.append(
        '<img src="scheduling_comparison.png" alt="Scheduling paired effects with window intervals">'
    )
    para(
        "All simulated costs, reserve deficiencies and unserved quantities refer only to this assumed fleet and solver. They do not measure real US outages, bills, emissions or social benefit. The forecast policies were fitted to the proxy, not trained end-to-end on UC regret; this experiment checks transfer to a scheduling model, not an implemented novel decision-focused scheduler."
    )
    heading("7. Closest verified literature and remaining access limit")
    for record in literature["sources"]:
        parts.append("<h3>" + html.escape(record["id"] + ": " + record["title"]) + "</h3>")
        para(record["inspection"])
        para("Overlap: " + record["overlap"] + " Research boundary: " + record["gap_candidate"])
        parts.append(
            '<p><a href="'
            + html.escape(record["url"], quote=True)
            + '">'
            + html.escape(record["url"])
            + "</a></p>"
        )
    para(
        "This targeted review contains10 research full-text comparisons and2 primary standards; L1 and L9 belong to the same study family. An additional2026 weather-physics defense paper remains a partial-access watch item. Nine search queries are logged with dates; two additional primary texts were checked on5 December. Indexed total hit counts are UNKNOWN because the search service does not expose them. This is not an exhaustive systematic review or a certified novelty clearance. Full text of the watch item and implementation comparisons with published robust methods remain necessary before any novelty claim."
    )
    heading("8. Final research setup and go/no-go gates")
    para(
        "Narrowed question: under explicit limits on compromised forecast producers, what evidence is sufficient to choose a safe fallback before a fixed decision deadline, and can that policy bound excess scheduling loss beyond an equally informed generic selector? Authenticated history and existing timestamp/version mechanisms are infrastructure. The potential contribution would be a new, justified evidence-to-decision rule with stated failure conditions, not their integration by itself."
    )
    para(
        "Go/no-go decision for the tested prototype: NO-GO for a superiority or novelty "
        "pitch. Its incremental-value gate failed against simpler controls, so the "
        "appropriate next step is an advisor scope/trust-assumption decision, not more "
        "tuning on these exposed dates. A new method, independent witness feasibility, "
        "published-method reproduction, network/recourse validation and a prospective "
        "holdout remain doctoral work. They are not declared completed by this package."
    )
    steps = [
        "Input-quality gate: define versioned raw/adjusted target and predictor semantics, source-flag/rejection rules and as-of availability; rebuild and rerun affected training, calibration and comparisons without overwriting the original benchmark. Archived adjusted values cannot be assumed available at past deadlines.",
        "Advisor scope decision: agree on a specific security contribution and a power-systems co-advisor. No supervision, funding, lab or utility access is confirmed; this work is self-funded public-data research.",
        "Trust-anchor feasibility: establish at least one genuinely independent uncompromised evidence channel or state a bounded compromise assumption. HRRR and GFS share NOAA production/observations; product diversity alone is insufficient. If no defensible anchor exists, pivot to provenance audit/assurance rather than guaranteed poison detection.",
        "Method gate: replace the inactive forecast-sensitivity threshold with a principled decision policy only if it beats the same-information selector and calibrated robust alternatives at a predeclared benign-cost budget. Include published robust/adversarial baselines and attacker families held out from development. Do not tune to these exposed dates.",
        "Scheduling gate: agree on topology, emergency prices, renewable uncertainty, recourse information, reserve definition and a numerical precision criterion. Require schedule-based sensitivity and cost-based training before claiming an operationally optimized gate.",
        "Prospective gate: freeze protocol/source/settings hashes; collect receiver-side, version-bound, independently anchored receipts before deadlines; preserve missed and late deliveries. Only future untouched dates can be a dissertation temporal holdout. Do not retroactively sign an archive and call it prospective evidence.",
        "Confirmatory gate: after the agreed holdout completes, evaluate a prespecified paired cost/regret endpoint, benign harm limit, persistent/adaptive compromise and common-mode failure, with calendar dependence and solver precision accounted for. Negative results remain reportable.",
    ]
    parts.append("<ol>" + "".join("<li>" + html.escape(t) + "</li>" for t in steps) + "</ol>")
    candidate_studies = [
        {
            "study": "Evidence semantics and limits",
            "question": "Which authenticated version/receipt facts distinguish decision-relevant worlds, and which benign/adversarial worlds remain observationally identical?",
            "required_result": "A precise threat/evidence model, explicit trusted roots and defensible limits; novelty against existing provenance and runtime assurance must be established.",
        },
        {
            "study": "Evidence-conditioned decision rule",
            "question": "Under a stated compromise budget, can an evidence-conditioned action rule reduce excess decision loss at a fixed benign-harm budget?",
            "required_result": "A new method or justified bound plus superiority to equally informed cost-sensitive and published robust methods. The current threshold gate does not satisfy this gate.",
        },
        {
            "study": "Prospective falsification and transfer",
            "question": "Does the frozen rule remain useful with genuinely received versions, natural delivery failures, unseen attack families and realistic scheduling uncertainty?",
            "required_result": "An untouched future temporal holdout with receipt/version preservation, a validated operating model, numerical checks and reported negative/common-mode outcomes.",
        },
    ]
    table(pd.DataFrame(candidate_studies).set_index("study"))
    para(
        "These are candidate dissertation studies for discussion, not promised papers "
        "or completed contributions. If independent evidence cannot be obtained, or a "
        "new policy cannot clear the method gate, pivot to a narrower provenance "
        "assurance/measurement problem with a separately verified novelty claim."
    )
    heading("9. Sources and review files")
    for title, url, note in datasets:
        parts.append(
            "<p><b>"
            + html.escape(title)
            + "</b>: <a href='"
            + html.escape(url, quote=True)
            + "'>"
            + html.escape(url)
            + "</a><br>"
            + html.escape(note)
            + "</p>"
        )
    para(
        "Main outputs: advisor_forecast_table.csv; paired_policy_effects.csv; policy_by_ba.csv; harm_shares.csv; calibration_transport_summary.csv; attack_frequency_sensitivity.csv; scheduling_summary.csv; scheduling_daily_with_bounds.parquet; scheduling_paired_effects.csv; scheduling_quality.json; policy_freeze.json; receipt_control_results.json. Full hourly inputs, action banks, fetched field metadata, model hashes and individual optimization records remain under outputs/dissertation_pre_meeting_v1. The source pilot folder and existing results are preserved."
    )
    parts.append("</body></html>")
    document = "\n".join(parts)
    for filename in ["forecast_controls.png", "scheduling_comparison.png"]:
        encoded = base64.b64encode((dest / filename).read_bytes()).decode()
        document = document.replace(f'src="{filename}"', f'src="data:image/png;base64,{encoded}"')
    (dest / "Full_Experiment_Report.html").write_text(document, encoding="utf-8")
    pitch = (
        "Professor Wang, Safe-Grid gave me a forecasting testbed across 20 US balancing authorities. "
        "I used it to ask whether source and arrival evidence can guide decisions when a weather "
        "feed is missing or a legitimate source supplies false data. I reproduced the pilot, "
        "corrected forecast-version joins, tested persistent and defense-aware poisoning, and "
        "checked transfer to constrained scheduling. The key negative finding is that my initial "
        "coupled gate does not beat stronger simple controls; its sensitivity condition adds no "
        "demonstrated value. The strongest weather-bias control has an interval including "
        "zero, and a source audit found extreme raw demand records inherited by training "
        "and calibration. That narrows the doctoral question: under explicit limits on source "
        "compromise, what independently received evidence can justify a fallback and bound "
        "decision harm? I want to use existing cryptographic tools, develop a method against "
        "matched-information baselines, and test it with future timestamped receipts and a "
        "power-systems co-advisor. Does that question fit your provenance and runtime CPS-defense agenda?"
    )
    pitch = pitch.replace("a20-", "a 20-")
    (dest / "Advisor_Pitch.txt").write_text(pitch + "\n", encoding="utf-8")
    setup = {
        "title": "Safe-Grid: Trust-Bounded Forecast Input Defense for Cyber-Physical Decisions",
        "author": "Manoj Pammina",
        "recommendation": "NARROW; no gate superiority and no statistically confirmed general harm from the strongest weather-bias control",
        "status": "expanded exploratory controls complete; source-quality remediation and doctoral confirmation remain incomplete",
        "research_gates": steps,
        "prospective_status": cfg["prospective_holdout"],
        "policy_freeze": frozen,
        "tests": tests,
        "lint": lint,
        "datasets": datasets,
        "scheduling_quality": s["quality"],
        "strongest_weather_bias_control": strong.to_dict(),
        "gpu_controls": gpu,
        "input_quality_audit": quality_audit,
        "candidate_dissertation_studies": candidate_studies,
        "trust_model": {
            "trusted_in_synthetic_fixture": [
                "receiver key",
                "receiver clock",
                "pinned version state",
            ],
            "compromised_capabilities_tested": [
                "valid-key false content",
                "withholding",
                "current-role rollback",
                "late delivery",
                "persistent current-and-cache bias",
                "common-producer product bias",
                "bounded defense-aware search",
            ],
            "not_established": [
                "independent honest weather witness",
                "historical receiver possession",
                "NOAA producer signatures",
                "end-to-end signed ingestion",
                "real attack attribution",
            ],
            "indistinguishability": "Identical observed absence cannot identify benign outage versus deliberate withholding; signatures on a digest cannot establish meteorological truth.",
        },
        "candidate_method": "UNKNOWN: the tested gate failed the incremental-value criterion; advisor-approved method development remains necessary",
        "abandoned_claims": [
            "federation-specific advantage",
            "new cryptographic timestamp protocol",
            "first weather-input poisoning attack",
            "first auditable or provenance-aware forecaster",
            "validated operational protection",
        ],
    }
    (dest / "Final_Research_Setup.json").write_text(json.dumps(setup, indent=2), encoding="utf-8")
    pdf_brief(root, dest, a, s, pitch, steps)
    print("Review dossier built:", dest, flush=True)


def pdf_brief(root, dest, a, s, pitch, steps):
    # Use the app's bundled reportlab if the research venv has no document tools.
    if importlib.util.find_spec("reportlab") is None:
        bundled = Path(
            r"C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1204-27-0_26.1204.27.0_x64__3k8sg7r9htsxt\dependencies\python\Lib\site-packages"
        )
        sys.path.append(str(bundled))
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="SmallBody", parent=styles["BodyText"], fontSize=9, leading=12, spaceAfter=8
        )
    )
    styles.add(ParagraphStyle(name="TableBody", parent=styles["BodyText"], fontSize=8, leading=10))
    story = []

    def p(text, style="SmallBody"):
        story.append(Paragraph(html.escape(clean_text(text)), styles[style]))

    def h(text):
        p(text, "Heading2")

    p("SAFE-GRID", "Title")
    p("Advisor discussion brief", "Heading1")
    p("Manoj Pammina | Exploratory pre-meeting controls | Initiated 4 December 2026")
    p(
        "Recommendation: narrow the question. Prior work establishes the security motivation; this pilot has not established the gate's advantage or general operational harm."
    )
    h("What the completed controls establish")
    p(
        "The1,194 BA-day calibrated pilot reproduces exactly. Matching both issuance and target UTC hour corrects1,713 cached inputs or missing values. Comparing only complete weather trajectories retains1,134 exposed BA-days across20 BAs. These2025/26 dates remain exploratory."
    )
    p(
        "A second forecast product, persistent poisoning, a same-information selector, robust and ablation controls, and defense-aware attacks were tested. Gate and evidence-only decisions are identical in all exposed evaluation cells; the sensitivity condition adds no demonstrated benefit."
    )
    table = a["table"][["clean", "fresh_neg2", "persistent_neg2"]]
    labels = {
        "always_fresh": "Fresh",
        "always_cached": "Cached",
        "coupled_gate": "Coupled gate",
        "equal_information_selector": "Same-info selector",
        "provenance_blind_robust": "Robust envelope",
    }
    rows = [["Policy", "Clean", "Fresh -2C", "Persistent -2C"]] + [
        [labels[k]] + [f"{v:.3f}" for v in row] for k, row in table.iterrows()
    ]
    t = Table(rows, colWidths=[190, 75, 85, 100])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183e55")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("LEADING", (0, 0), (-1, -1), 12),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#edf3f6"), colors.white]),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([t, Spacer(1, 8)])
    p(
        "Values: mean asymmetric forecast loss / fixed2024 daily load (%); lower is better. These are forecast-loss proxies, not electricity bills or actual grid losses."
    )
    h("What it does not establish")
    p(
        "Signatures do not authenticate weather truth. The receipt checks use synthetic replay keys, not historical NOAA receipts. HRRR and GFS are diverse products from the same producer, not independent uncompromised witnesses. Calibration transported poorly; the cause is unresolved. A more complex defense cannot be justified from attack sensitivity alone."
    )
    p(
        "Stronger controls:160 directly trained quantile models reproduce all40 original "
        "median refits exactly. A newer00Z cycle precedes every sampled deadline by archive "
        "headers. With a direct5/6 model and2024 source calibration, its -2C penalty is "
        "+0.787 percentage points, with a six-window interval [-0.154,+1.744] including "
        "zero. This is an exploratory mean, not statistically confirmed general harm."
    )
    story.append(PageBreak())
    h("Scheduling check")
    p(
        f"The pinned IEEE PES PGLIB-UC test fleet was evaluated on {s['quality']['ba_days']} BA-days through {s['quality']['unique_jobs']:,} unique commitment/redispatch jobs. It includes73 thermal units, ramp/minimum-up/down and startup constraints. This is a scaled single-bus simulation with stated reserve/emergency prices and known renewable profiles, not an actual BA network."
    )
    p(
        f"Maximum feasibility residual: {s['quality']['max_constraint_violation']:.3g}. All{s['quality']['forecast_policy_unique_jobs']:,} policy plans meet the2% gap target. One of340 perfect-foresight jobs remains at2.78% and uses regret bounds. The1,118 initial misses received120/360-second refinements selected by planning quality only. These are finite-budget algorithms with stated numerical limits."
    )
    story.append(Image(str(dest / "scheduling_comparison.png"), width=468, height=248))
    p(
        "For fresh -2C, the gate's mean paired simulated cost is24.52% higher than the "
        "same-information selector (six-window interval[+6.48%,+44.31%]). This is "
        "evidence against this prototype on the assumed fleet, not an estimate of "
        "real-world economic damage or a guarantee over all near-optimal schedules."
    )
    h("Narrowed doctoral question")
    p(
        "Under explicit limits on compromised producers, what receiver-side evidence is sufficient to choose a fallback before a decision deadline, and can a justified policy bound excess scheduling loss beyond an equally informed generic selector?"
    )
    p(
        "The potential contribution must be a new, justified evidence-to-decision rule and its failure conditions. TUF/RFC3161, resilient provenance forecasting (Gheyas2022), weather attacks with UC/dispatch harm (Chen/Tan/Zhang2019), adaptive missing-feature forecasting (Stratigakos/Andrianesis2025), and decision-focused learning already cover the broad ingredients."
    )
    story.append(PageBreak())
    h("GPU architecture check and source-quality audit")
    p(
        "The RTX2080SUPER ran batched frozen local/centralized neural models across all "
        "20BAs, adding11,940 daily records. An independent CUDA replay verified all "
        "163,296 primary loss/exceedance records (maximum loss discrepancy4.3e-14). "
        "Selected-date CPU/GPU neural predictions agree within0.03125MW. GPU work "
        "finished in4.48seconds; the scheduling solver used44.83CPU-worker hours."
    )
    p(
        "Local and centralized neural -2C mean effects are+1.297 and+0.912 normalized "
        "proxy points, with nominal six-window intervals above zero. These are "
        "exploratory MSE-plus-offset architecture controls, not validation of the "
        "security gate. The directly cost-sensitive tree control's interval includes "
        "zero. Do not select a preferred architecture after inspecting these outcomes."
    )
    h("A verified archive can still contain bad measurements")
    p(
        "A train-based extreme-value screen found18 records (16train,2validation) "
        "across NEVP,PACE,SRP,SWPP andTVA. All18 match raw source rows, while "
        "the archive's adjusted/imputed values differ. Examples below use interval-start "
        "UTC after converting EIA end-of-hour labels."
    )
    quality_rows = [
        ["BA / UTC interval", "Raw MW", "Adjusted MW"],
        ["TVA: 18 Dec2024 14:00", "9,971,121", "16,915"],
        ["SWPP: 13 Jun2023 01:00", "3,621,097", "34,371"],
        ["SRP: 03 Jun2023 20:00", "70,313", "4,947"],
    ]
    quality_table = Table(quality_rows, colWidths=[250, 100, 100])
    quality_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183e55")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.extend([quality_table, Spacer(1, 10)])
    p(
        "None is directly in the selected pilot days, but historical training/scaling "
        "and calibration inherit these values. TVA's full-year mean is6.02% above "
        "its mean with the flagged row excluded. The huge weekly lag also caused "
        "a2MW CPU/GPU rounding difference on one full-year validation row; that "
        "numerical exception is disclosed in the full report."
    )
    p(
        "Excluding all five flagged BAs leaves a+23.05% simulated gate cost penalty "
        "versus the selector (interval[+6.26%,+41.44%]). That sensitivity does not "
        "repair training or establish validity of all remaining rows. Adjusted values "
        "are not certified truth or proven available at historical forecast deadlines."
    )
    p(
        "Required next step: define a versioned source-quality/as-of policy and rerun "
        "affected data preparation, training and calibration before a clean-data or "
        "submission-readiness claim. Original artifacts are preserved."
    )
    story.append(PageBreak())
    h("Next gates requiring advisor agreement")
    compact_steps = [
        "Define a source-quality/as-of policy and rerun affected work in a new benchmark version.",
        "Agree on a specific security contribution and a power-systems co-advisor.",
        "Establish an independent trusted evidence channel or state a bounded-compromise assumption.",
        "Beat matched-information, cost-sensitive and published robust baselines at an agreed benign-harm budget.",
        "Agree on network, reserve, recourse and optimization-precision assumptions.",
        "Freeze source/settings hashes and collect independently anchored weather and demand-version receipts before deadlines.",
        "Use only future untouched dates for confirmation, with held-out attack families and calendar dependence accounted for.",
    ]
    for i, text in enumerate(compact_steps, 1):
        p(str(i) + ". " + text)
    h("60-second pitch")
    p(pitch)
    p(
        "Documented fit: Professor Wang's provenance and runtime IoT/CPS defense work, including IoTWarden and RESTRAIN. His supervision, any power-systems co-advising, testbed access and funding are unconfirmed. Self-funded public-data workstation research."
    )
    p(
        "Full tables, source URLs, execution assumptions, literature inspection status and file map: Full_Experiment_Report.html in the same review folder."
    )
    story.append(PageBreak())
    h("Data, code and closest sources")
    references = [
        (
            "Demand source: PUDL EIA Form930 v99.0.0 (ten archive checksums verified)",
            "https://zenodo.org/records/23856424",
        ),
        ("NOAA HRRR forecast archive", "https://registry.opendata.aws/noaa-hrrr-pds/"),
        ("NOAA GFS forecast archive", "https://registry.opendata.aws/noaa-gfs-bdp-pds/"),
        (
            "IEEE PES PGLIB-UC pinned benchmark",
            "https://github.com/power-grid-lib/pglib-uc/tree/39a7f38cf4703de92f0291f0c873c2e98c789301",
        ),
        (
            "Baseline SAFE-GRID source (new control dossier remains local)",
            "https://github.com/manojpammina1/safe-grid",
        ),
        (
            "Gheyas et al. 2022: provenance and resilient demand forecasting",
            "https://doi.org/10.3390/app121910093",
        ),
        (
            "Chen, Tan and Zhang2019: weather-input attacks and operations",
            "https://arxiv.org/abs/1904.06606",
        ),
        (
            "Stratigakos and Andrianesis2025: adaptive missing-feature forecasting",
            "https://arxiv.org/abs/2503.20410",
        ),
        (
            "Bartz-Beielstein et al. 2026: live deadline-aware, auditable forecasting",
            "https://arxiv.org/abs/2608.05018v4",
        ),
        (
            "Existing version/freshness protection: TUF",
            "https://theupdateframework.github.io/specification/latest/",
        ),
        (
            "Existing trusted timestamp protocol: RFC3161",
            "https://datatracker.ietf.org/doc/html/rfc3161",
        ),
        (
            "Professor Wang's documented publications",
            "https://webpages.charlotte.edu/wwang22/Research/publications.html",
        ),
    ]
    for title, url in references:
        story.append(
            Paragraph(
                html.escape(clean_text(title))
                + "<br/>"
                + f'<link href="{url}">[{html.escape(url)}]</link>',
                styles["SmallBody"],
            )
        )
    h("Evidence boundaries")
    p(
        "All2025/2026 outcomes are exploratory. Historical receiver receipts, independent "
        "source trust, actual BA networks and observed attacks are unavailable. The2026 "
        "physics-aware weather-defense watch paper was verified only in part; complete "
        "text and a published robust-method comparison remain necessary before novelty "
        "clearance. The tested robust envelope is not a full robust unit-commitment solver."
    )

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#507080"))
        canvas.drawString(42, 24, "SAFE-GRID | Exploratory research discussion | Manoj Pammina")
        canvas.drawRightString(570, 24, str(doc.page))

    doc = SimpleDocTemplate(
        str(dest / "Safe_Grid_Advisor_Brief.pdf"),
        pagesize=letter,
        rightMargin=42,
        leftMargin=42,
        topMargin=36,
        bottomMargin=42,
        title="SAFE-GRID: pre-meeting research controls",
        author="Manoj Pammina",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
