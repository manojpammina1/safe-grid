"""Draft the exact author-review protocol from completed validation receipts only."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from safegrid.config.leakage_protocol import ARMS, CELLS
from safegrid.data.noaa import BA_REPORTING_TIMEZONE

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def draft(destination, leakage, cold_start):
    if destination.exists() or destination.with_suffix(".yaml.sha256").exists():
        raise FileExistsError("Retain the existing draft and choose a fresh output")
    data = yaml.safe_load((ROOT / "configs/data/eia930_v5.yaml").read_text())
    if not data["noaa_enable_proposed_stations"] or data["noaa_allow_proxy"]:
        raise ValueError("The author-approved real stations must be enabled without proxies")
    integrity = read_json(ROOT / "outputs/results_integrity_20261111.json")
    if any(integrity[key] for key in ("changed_files", "removed_files", "added_files")):
        raise ValueError("Resolve the results-integrity check before drafting")
    la_settings = read_json(leakage / "tables/frozen_settings.json")
    cs_settings = read_json(cold_start / "selected_settings.json")
    cs_choices = read_json(cold_start / "frozen_choices.json")
    la_table = pd.read_csv(leakage / "tables/per_ba.csv")
    cs_table = pd.read_csv(cold_start / "per_ba.csv")
    if len(cs_table) != 20 * 3 * 11 or cs_table.duplicated(["ba_id", "k", "arm"]).any():
        raise ValueError("Cold-start validation must be complete before freezing")
    primary = la_table.query("cell == 'dfout_wfcst' and screen == 'all'")
    medians = primary.groupby("arm").nmae.median()
    local_best = "local" if medians.local < 0.98 * medians.local_lgbm else "local_lgbm"
    checkpoints = []
    for cell in CELLS:
        if set(la_settings[cell]) != set(ARMS):
            raise ValueError(f"Incomplete full-history settings for {cell}")
        for arm in ("local", "centralized", "fedavg", "ditto"):
            for seed in range(5):
                stats = read_json(leakage / cell / arm / f"seed{seed}/metrics_per_ba.json")[
                    "budget"
                ]
                unit = "rounds" if "selected_round" in stats else "epochs"
                checkpoints.append(
                    {
                        "cell": cell,
                        "arm": arm,
                        "seed": seed,
                        "unit": unit,
                        "selected": stats.get("selected_round", stats.get("selected_epochs")),
                    }
                )
    sensitivity = ROOT / "outputs/leakage_primary_sensitivity"
    sensitivity_checkpoints = []
    for arm in ARMS:
        copied = read_json(sensitivity / "dfout_wfcst" / arm / "selected_settings.json")
        if copied["selected"] != la_settings["dfout_wfcst"][arm]:
            raise ValueError("Coverage sensitivity must keep the primary hyperparameters fixed")
        if arm in {"local", "centralized", "fedavg", "ditto"}:
            for seed in range(5):
                stats = read_json(
                    sensitivity / "dfout_wfcst" / arm / f"seed{seed}/metrics_per_ba.json"
                )["budget"]
                sensitivity_checkpoints.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "unit": "rounds" if "selected_round" in stats else "epochs",
                        "selected": stats.get("selected_round", stats.get("selected_epochs")),
                    }
                )
    tier_files = {name: ROOT / f"configs/tiers/{name}.yaml" for name in CELLS}
    receipt_paths = [
        leakage / "cohort/manifest.json",
        leakage / "tables/frozen_settings.json",
        leakage / "tables/per_ba_seed.csv",
        leakage / "tables/training_budgets.csv",
        leakage / "tables/effects.csv",
        leakage / "tables/common_cohort_coverage.csv",
        sensitivity / "cohort/manifest.json",
        sensitivity / "sensitivity_design.json",
        sensitivity / "summary.csv",
        sensitivity / "cohort_drop_reasons.csv",
        cold_start / "selected_settings.json",
        cold_start / "frozen_choices.json",
        cold_start / "per_ba.csv",
        cold_start / "per_ba_ratios.csv",
        cold_start / "decomposition.csv",
        cold_start / "v4_original_secondary.csv",
        cold_start / "bytes.csv",
        cold_start / "donor_budgets.csv",
        cold_start / "hybrid_control_protocol.json",
        cold_start / "hybrid_control_summary.csv",
        cold_start.parent / "profile.json",
        ROOT / "outputs/cold_start_gate/val/gate_summary.json",
        ROOT / "lit_review/claims_final.md",
        ROOT / "lit_review/novelty_matrix.md",
        ROOT / "lit_review/screening_counts.json",
        ROOT / "data/raw/hrrr/stations.json",
        ROOT / "data/raw/hrrr/grid_locations.json",
        ROOT / "data/raw/hrrr/availability_summary.json",
        ROOT / "data/processed/eia930_v5_hrrr_forecasts.coverage.json",
        ROOT / "outputs/results_integrity_20261111.json",
        ROOT / "outputs/novelty_environment.json",
        ROOT / "outputs/validation_verification.json",
        ROOT / "outputs/unit_check_and_exposure_log.json",
        ROOT / "reports/validation_b/SOURCE_MANIFEST.json",
        ROOT / "data/processed/eia930_v5_t0_development.parquet",
        ROOT / "data/processed/eia930_v5_weather_approved.parquet",
        ROOT / "data/processed/eia930_v5_hrrr_forecasts.parquet",
        *tier_files.values(),
        ROOT / "configs/data/eia930_v5.yaml",
        ROOT / "configs/cold_start.yaml",
        ROOT / "configs/experiments/eia930_v5_gate.yaml",
    ]
    source_files = [
        ROOT / "safegrid/data/holdout.py",
        ROOT / "safegrid/data/eia930_v5.py",
        ROOT / "safegrid/data/leakage.py",
        ROOT / "safegrid/config/leakage_protocol.py",
        ROOT / "safegrid/config/forecast_task.py",
        ROOT / "safegrid/data/eia930_bulk.py",
        ROOT / "safegrid/data/hrrr.py",
        ROOT / "safegrid/features/lags.py",
        ROOT / "safegrid/features/weather.py",
        ROOT / "safegrid/features/temporal.py",
        ROOT / "safegrid/data/noaa.py",
        ROOT / "safegrid/federated/cold_start.py",
        ROOT / "safegrid/federated/factorial.py",
        ROOT / "safegrid/federated/validation.py",
        ROOT / "safegrid/federated/flower_client.py",
        ROOT / "safegrid/federated/loop.py",
        ROOT / "safegrid/federated/partitions.py",
        ROOT / "safegrid/federated/scaling.py",
        ROOT / "safegrid/federated/runner.py",
        ROOT / "safegrid/training/seeds.py",
        ROOT / "safegrid/training/resources.py",
        ROOT / "safegrid/models/fed_residual_mlp.py",
        ROOT / "safegrid/models/lightgbm_model.py",
        ROOT / "safegrid/evaluation/leakage.py",
        ROOT / "safegrid/evaluation/cluster_stats.py",
        ROOT / "safegrid/evaluation/df_quality.py",
        ROOT / "scripts/run_leakage_audit.py",
        ROOT / "scripts/run_cold_start.py",
        ROOT / "scripts/analyze_leakage.py",
        ROOT / "scripts/analyze_primary_coverage.py",
        ROOT / "scripts/analyze_cold_start.py",
        ROOT / "scripts/analyze_hybrid_control.py",
        ROOT / "scripts/finalize_leakage_references.py",
        ROOT / "scripts/verify_validation_outputs.py",
        Path(__file__),
    ]
    protocol = {
        "study": "SAFE-GRID Paper B: operator-scale input-timing and cold-start evaluation",
        "version": "draft-1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "author_approval": "PENDING: approve this exact SHA-256 before any holdout target access",
        "source_commit_before_prereg": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "execution_environment": read_json(ROOT / "outputs/novelty_environment.json"),
        "execution_mode": "single-host in-process federated simulation on public BA data",
        "development_scope": (
            "2024 validation selection only; no registered 2025 or 2026-Jan-Oct BA holdout "
            "targets accessed. An unsolicited public November-2026 US aggregate search "
            "snippet was seen during unit checking, outside the study period/cohort; "
            "no model selection/scoring used it. See the explicit exposure receipt."
        ),
        "archive": {
            "record": data["archive_record"],
            "version": data["archive_version"],
            "url": "https://zenodo.org/records/23856424",
            "md5": data["archive_md5"],
        },
        "splits": data["splits"],
        "bas": data["bas"],
        "reporting_timezones": {ba: BA_REPORTING_TIMEZONE[ba] for ba in data["bas"]},
        "stations": read_json(ROOT / "data/raw/hrrr/stations.json"),
        "station_approval": "All eight changes explicitly approved by the author in this chat",
        "station_source": "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv",
        "task": {
            "origin": "local midnight starting the target day; prior day is D",
            "horizon": "all hourly intervals of local D+1 (23/24/25 hours across DST)",
            "timestamps": "UTC interval start; BA reporting clock determines local day/split",
            "target_units": "MW, matching Demand (MW) in the pinned 2022 BALANCE CSV header",
            "publication_delay_hours_after_interval_end": 1,
            "demand_vintage_limit": (
                "Publication lag is a modeled availability rule. Historical demand "
                "vintages are not reconstructed; the pinned retrospective release is used."
            ),
            "latest_demand_interval_start": "origin minus 2 hours",
            "demand_lags_hours": [24, 48, 168],
            "lag_lookup": "exact UTC offsets and origin availability; 24/48 missing values use 168",
            "target_cleaning": "missing/nonpositive demand becomes NaN; no new outlier deletion",
            "default_residual_base": "demand_lag_168",
            "holiday_calendar": "pandas USFederalHolidayCalendar",
            "degree_hour_base_f": 65.0,
        },
        "coverage": {
            "ba_exclusion": "more than 5% missing reported UTC timestamps in any split",
            "holdout_target_value_completeness": (
                "UNKNOWN until approved scoring; timestamp audit only"
            ),
            "observed_weather": "real approved stations only; fail above 2% missing temperature",
            "proxy_fallback": False,
            "comparison_rows": "identical BA/UTC rows usable in all seven cells and comparators",
            "target_imputation": False,
            "empty_ba_rule": "halt and report; never silently omit a BA from the registered cohort",
        },
        "hrrr": {
            "bucket": "noaa-hrrr-bdp-pds",
            "path": "hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfFF.grib2",
            "variable": "TMP:2 m above ground",
            "primary_cycle_utc": 12,
            "fallback_cycle_utc": 6,
            "fallback": "earlier 06Z on D only, whole BA-origin; never observations/later cycles",
            "extraction": "nearest approved station grid cell; logged .idx byte ranges",
            "validity": (
                "issue_time <= origin and archive LastModified <= origin for every used row"
            ),
            "availability_evidence": read_json(ROOT / "data/raw/hrrr/availability_summary.json"),
            "availability_limit": (
                "archive LastModified is a conservative proxy, not historical ingestion SLA"
            ),
            "missing_origins": (
                "report each BA; halt for author review above 2% instead of changing the "
                "primary cell"
            ),
        },
        "leakage": {
            "primary_cell": "dfout_wfcst",
            "cells": {name: yaml.safe_load(path.read_text()) for name, path in tier_files.items()},
            "interpretation": (
                "DF-in and observed-weather cells are availability-oracle diagnostics only"
            ),
            "neural_seeds": [0, 1, 2, 3, 4],
            "tree_seeds": [0],
            "arms": list(ARMS),
            "comparators": ["seasonal_naive", "eia_df"],
            "eia_reference": "late-available operator forecast, not available at the model origin",
            "selection": (
                "separately per cell/arm, seed 0, median BA validation nMAE; stable grid "
                "order breaks ties"
            ),
            "grid": {
                "lr": [0.001, 0.003, 0.005, 0.01],
                "ditto_lambda": [0.01, 0.1, 1.0],
                "lgbm_leaves": [31, 63],
            },
            "neural_budget": yaml.safe_load(
                (ROOT / "configs/experiments/eia930_v5_gate.yaml").read_text()
            )["neural"],
            "neural_architecture": (
                "14 primary inputs; 64/32 ReLU hidden layers, scalar residual; train-fit "
                "per-BA z-scaling"
            ),
            "lightgbm": {
                "objective": "quantile",
                "quantile": 0.5,
                "trees": 500,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "n_jobs": 1,
            },
            "selected_settings": la_settings,
            "frozen_checkpoints": checkpoints,
            "full_history_local_best": local_best,
            "holdout_fit_policy": (
                "original 2022-2023 training rows only; replay frozen per-seed checkpoints, "
                "no holdout early stopping or refitting on validation labels"
            ),
            "common_seasonal_reference": (
                "exact timestamp-based 168-hour demand, including legacy-cell scoring/MASE; "
                "legacy model inputs retain row shifts"
            ),
        },
        "cold_start": {
            "primary_cell": "dfout_wfcst",
            "target_bas": data["bas"],
            "donors": "all 19 other BAs, target always absent",
            "k_days": [30, 90, 365],
            "seeds": [0, 1, 2],
            "window_local_days": 56,
            "validation_onboarding": ["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"],
            "H1_onboarding": ["2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01"],
            "H2_onboarding": ["2026-01-01", "2026-04-01", "2026-07-01"],
            "history": (
                "exact k local calendar days, only published raw observations; first seven "
                "days warm target lags"
            ),
            "donor_cutoff": "published donor data from 2022 through onboarding minus 2 hours",
            "target_scaling": "fitted only on k-day usable target fitting rows",
            "zero_shot_definition": (
                "No model-weight updates, but supervised target normalization uses "
                "the available k-day fitting history; not zero target observations"
            ),
            "window_updates": (
                "rolling daily published demand inputs; no refit during the 56-day window"
            ),
            "config": yaml.safe_load((ROOT / "configs/cold_start.yaml").read_text()),
            "donor_profile": read_json(cold_start.parent / "profile.json"),
            "selected_adaptation": cs_settings,
            "local_best": cs_choices["local_best"],
            "choices_by_k": cs_choices["choices_by_k"],
            "ratios": {
                "TG": "local_best/pool_ft",
                "FC": "fed_ft/pool_ft",
                "PE": "fed_ft/selected_personalized",
                "NFB": "local_best/selected_federated_or_hybrid",
            },
            "ratio_aggregation": cs_choices["ratio_aggregation"],
            "H3_aggregation": cs_choices["h3_aggregation"],
            "gain_harm": "ratio strictly below 0.98; FC diagnostic harm strictly above 1.02",
            "selection_scope": (
                "one global choice per k, never per target; shared pool/fed adaptation "
                "epochs and LR"
            ),
            "compute_limit": (
                "report unequal realized selected donor budgets; FC is a protocol "
                "comparison, not isolated causality"
            ),
        },
        "primary_coverage_sensitivity": {
            "status": "secondary descriptive; main and cold-start choices unchanged",
            "cohort": (
                "all positive-target/exact-seasonal-reference rows usable by dfout_wfcst, "
                "without EIA-forecast or observed-weather missingness conditions"
            ),
            "hyperparameters": "fixed to the main dfout_wfcst choices; no new grid",
            "neural_seeds": [0, 1, 2, 3, 4],
            "tree_seeds": [0],
            "comparators": ["seasonal_naive"],
            "eia_reference": (
                "omitted on this cohort because it can be missing; "
                "never filter deployable rows for it"
            ),
            "validation_selection": "same early-stopping caps on the expanded validation cohort",
            "frozen_checkpoints": sensitivity_checkpoints,
            "holdout_metrics": (
                "full-primary-eligible nMAE plus shared-row ratio with main training "
                "denominator; no extra confirmatory hypothesis"
            ),
            "cold_start_repeated_on_this_cohort": False,
            "interpretation": (
                "coverage/fitting protocol sensitivity, not an isolated causal mask effect"
            ),
        },
        "hybrid_combination_control": {
            "role": (
                "secondary descriptive control; "
                "not a new confirmatory hypothesis or selection candidate"
            ),
            "protocol": read_json(cold_start / "hybrid_control_protocol.json"),
            "holdout_policy": (
                "compute the same 50/50 local-LightGBM/pooled-FT combination; "
                "compare to the frozen federated hybrid on identical rows"
            ),
        },
        "metrics": {
            "nmae": "MAE / BA mean training load; cold start uses mean legal raw k-day history",
            "mase": "MAE / mean training absolute exact-168-hour seasonal error",
            "daily_peak_mae": "mean absolute difference of daily maximum MW within BA local days",
            "peak_timing_error_hours": (
                "absolute elapsed UTC hours between within-local-day peak instants; earliest "
                "timestamp breaks ties"
            ),
            "full_history_aggregation": "mean metric across seeds within BA, then BA median",
            "intervals": "paired BA percentile bootstrap, 10000 resamples, seed 2026",
            "quality_sensitivity": (
                "with and without invalid EIA forecast BA-days or daily MAE >5 times that "
                "BA's median noninvalid training daily EIA MAE; flags never used for "
                "fitting/selection"
            ),
            "claim_inflation": (
                "pooled-MAE percentage, median per-BA ratio percentage and number of BAs "
                "beating EIA, all labeled separately"
            ),
        },
        "hypotheses": {
            "H1": {
                "quantity": "Ditto / frozen full-history local_best BA nMAE",
                "median_max": 0.98,
                "upper_ci_below": 1.0,
                "any_error_harm_max_BAs": 4,
                "any_error_harm": "ratio strictly above 1.0",
            },
            "H2_at_30_and_90": {
                "quantity": "local_best / selected federated-or-hybrid arm (NFB)",
                "median_min": 1.05,
                "lower_ci_above": 1.0,
                "gain_harm_max_BAs": 4,
            },
            "H3": {
                "quantity": "fed_ft/pool_ft, mean within BA across dates and k",
                "median_max": 1.03,
                "upper_ci_below": 1.05,
            },
            "multiplicity": {
                "method": "Holm",
                "alpha": 0.05,
                "family": ["H1", "H2@30", "H2@90", "H3"],
                "tests": (
                    "one-sided paired Wilcoxon of log ratios: H1 <0, H2 >0, H3 "
                    "log(FC/1.05)<0; criteria and CI must also pass"
                ),
            },
            "validation_inference": "descriptive after selection only; no confirmatory claims",
            "H2_amendment_for_explicit_author_review": {
                "v4_original": (
                    "FedAvg-fine-tuned / local-LightGBM median <=0.95, upper CI <1, harm "
                    "<=4/20 at k30/90"
                ),
                "latest_CS4_primary": (
                    "NFB >=1.05, lower CI >1, gain harm <=4/20; selected global "
                    "federated-or-hybrid arm"
                ),
                "treatment": (
                    "Latest CS.4 definition is primary in this DRAFT; retain original "
                    "fixed-arm v4 definition as secondary. Author approval of this exact "
                    "draft must explicitly cover this amendment."
                ),
            },
            "H4_descriptive": (
                "per-BA error ratios to EIA with/without quality flags; k365 cold start, BA "
                "characteristics, bytes and timing"
            ),
        },
        "holdout_sealing": {
            "required_approval": (
                "freeze JSON approved=true and prereg_sha256 equal the SHA-256 of this exact file"
            ),
            "H2_requirement": (
                "H1 completion receipt with split=H1, status=complete and matching prereg hash"
            ),
            "order": [
                "H1 2025 single scoring pass",
                "H2 2026-01 through 2026-10 single scoring pass",
            ],
            "development_runners": (
                "currently reject non-validation even after guard; separately configure "
                "approved scoring execution before opening holdout targets"
            ),
            "no_adaptive_changes": (
                "no model, threshold, exclusion, feature or headline selection based on "
                "holdout outcomes"
            ),
        },
        "claim_limits": [
            (
                "No first/new-algorithm/general-new-decomposition claim; follow "
                "lit_review/claims_final.md"
            ),
            "No holdout generalization claim from validation selection",
            (
                "No headline EIA-improvement percentage unless median ratio <1 in BOTH H1 "
                "and H2, labeled by cell and aggregation"
            ),
            "No formal privacy, DP, economic savings or completed benchmark-release claim",
            "No operational utility deployment or metered production network claim",
            (
                "If the selected cold-start arm is the hybrid, label its "
                "local-plus-federated composition"
            ),
        ],
        "receipts_sha256": {
            path.relative_to(ROOT).as_posix(): sha256(path) for path in receipt_paths
        },
        "source_sha256": {
            path.resolve().relative_to(ROOT).as_posix(): sha256(path) for path in source_files
        },
    }
    protocol["source_sha256_lf_normalized"] = {
        path.resolve().relative_to(ROOT).as_posix(): hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for path in source_files
    }
    protocol["source_hash_conventions"] = (
        "source_sha256 records exact local source bytes, including pre-existing CRLF; "
        "source_sha256_lf_normalized supports the repository's LF checkouts. "
        "The source ZIP preserves exact raw bytes. Data/receipt hashes always use raw bytes."
    )
    snapshot = ROOT / "reports/validation_b" / f"{destination.stem}_source_snapshot.zip"
    if snapshot.exists():
        raise FileExistsError(f"Retain the existing source snapshot: {snapshot}")
    with zipfile.ZipFile(snapshot, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in dict.fromkeys(
            [
                *source_files,
                *tier_files.values(),
                ROOT / "configs/data/eia930_v5.yaml",
                ROOT / "configs/cold_start.yaml",
                ROOT / "configs/experiments/eia930_v5_gate.yaml",
            ]
        ):
            archive.write(path, path.resolve().relative_to(ROOT).as_posix())
    protocol["source_snapshot"] = {
        "path": snapshot.relative_to(ROOT).as_posix(),
        "sha256": sha256(snapshot),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(protocol, handle, sort_keys=False, allow_unicode=False, width=98)
    digest = sha256(destination)
    destination.with_suffix(".yaml.sha256").write_text(f"{digest}  {destination.name}\n")
    print(json.dumps({"draft": str(destination), "sha256": digest, "approval": "PENDING"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "configs/prereg_b.yaml")
    parser.add_argument("--leakage", type=Path, default=ROOT / "outputs/leakage")
    parser.add_argument("--cold-start", type=Path, default=ROOT / "outputs/cold_start/val")
    args = parser.parse_args()
    draft(args.out, args.leakage, args.cold_start)
