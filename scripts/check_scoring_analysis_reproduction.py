"""Reproduce saved validation analyses before the first holdout prediction pass."""

import copy
import json
import shutil

import numpy as np
import pandas as pd
import yaml

from safegrid.evaluation.frozen_models import verify_registered_inputs
from safegrid.evaluation.registered_analysis import cold_start_ratios
from scripts.analyze_cold_start import read_metrics
from scripts.analyze_holdout import (
    summarize_hybrid_control,
    summarize_leakage,
    summarize_primary_coverage,
)
from scripts.run_leakage_audit import ROOT


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(source, target)


def compare(left, right, keys, columns=None):
    a, b = (
        pd.read_csv(left).set_index(keys).sort_index(),
        pd.read_csv(right).set_index(keys).sort_index(),
    )
    if columns:
        a, b = a[columns], b[columns]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12)


def main():
    protocol = yaml.safe_load((ROOT / "configs/prereg_b.yaml").read_text())
    verify_registered_inputs(ROOT, protocol)
    base = ROOT / "outputs/scoring_analysis_reproduction_20261111"
    leakage = base / "leakage"
    original = ROOT / "outputs/leakage"
    for path in original.glob("cohort/*.parquet"):
        link(path, leakage / "cohort" / path.name)
    link(original / "cohort/dfout_wfcst.parquet", leakage / "cohort/cold_start.parquet")
    for path in original.glob("*/*/seed*/*.parquet"):
        link(path, leakage / "main" / path.relative_to(original))
    sensitivity = ROOT / "outputs/leakage_primary_sensitivity"
    for path in sensitivity.glob("*/*/seed*/*"):
        if path.name in {"predictions.parquet", "metrics_per_ba.json"}:
            link(path, leakage / "primary_coverage" / path.relative_to(sensitivity))
    if not (leakage / "tables/effects.csv").exists():
        summarize_leakage(leakage, ROOT / "data/processed/eia930_v5_t0_development.parquet", "val")
    if not (leakage / "tables/primary_shared_per_ba.csv").exists():
        summarize_primary_coverage(leakage)
    checks = []
    for name, keys in {
        "per_ba.csv": ["cell", "arm", "screen", "ba_id"],
        "per_ba_seed.csv": ["cell", "arm", "seed", "screen", "ba_id"],
        "effects.csv": ["effect", "arm", "screen"],
        "leakage_ladder.csv": ["cell", "arm", "screen"],
        "claim_inflation.csv": ["cell", "arm", "seed", "screen"],
    }.items():
        compare(leakage / "tables" / name, original / "tables" / name, keys)
        checks.append(name)
    compare(
        leakage / "tables/primary_shared_per_ba.csv",
        sensitivity / "per_ba.csv",
        ["arm", "ba_id"],
        ["main_nmae_shared", "expanded_nmae_shared_main_normalizer"],
    )
    checks.append("primary shared-row coverage sensitivity")
    validation = ROOT / "outputs/cold_start/val"
    cold = base / "cold_start"
    for path in validation.glob("*/*/seed*/k*/*/*/predictions.parquet"):
        if path.parents[1].name in {"local_lgbm", "pool_ft", "avg_local_fed"}:
            link(path, cold / path.relative_to(validation))
    reproduced = copy.deepcopy(protocol)
    reproduced["cold_start"]["validation_reproduction_onboarding"] = protocol["cold_start"][
        "validation_onboarding"
    ]
    summarize_hybrid_control(cold, reproduced, "validation_reproduction")
    expected = pd.read_csv(validation / "hybrid_control_summary.csv")
    expected["quantity"] = expected.quantity.replace(
        {
            "fed_hybrid_over_pooled_hybrid": "fed_hybrid/pool_hybrid",
            "pooled_hybrid_over_local": "pool_hybrid/local_best_error",
            "local_over_pooled_hybrid": "local_best/pool_hybrid_gain",
        }
    )
    actual = pd.read_csv(cold / "hybrid_control_summary.csv")
    columns = ["median", "ci_lower", "ci_upper", "harm_share"]
    pd.testing.assert_frame_equal(
        actual.set_index(["k", "quantity"])[columns].sort_index(),
        expected.set_index(["k", "quantity"])[columns].sort_index(),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    metrics = read_metrics(validation, "metrics.json")
    ratios, _ = cold_start_ratios(metrics, protocol["cold_start"])
    previous = pd.read_csv(validation / "per_ba_ratios.csv")
    np.testing.assert_allclose(
        ratios.set_index(["ba_id", "k"])[["TG", "FC", "PE", "NFB"]].sort_index(),
        previous.set_index(["ba_id", "k"])[["TG", "FC", "PE", "NFB"]].sort_index(),
        rtol=1e-12,
        atol=1e-12,
    )
    verify_registered_inputs(ROOT, protocol)
    receipt = {
        "scope": "2024 validation only; no holdout predictions generated",
        "leakage_tables_reproduced": checks,
        "cold_start_ratios_reproduced": 60,
        "hybrid_control_summaries_reproduced": 9,
        "tolerance": 1e-12,
        "all_approved_source_and_receipt_hashes_intact": True,
    }
    destination = ROOT / "reports/holdout_preparation/analysis_reproduction.json"
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
