"""Pretrain fixed H1 donor banks without producing holdout predictions."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from safegrid.config.forecast_task import load_feature_tier
from safegrid.data.holdout import require_holdout_authorization
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.federated.cold_start import history_client
from safegrid.federated.donor_identity import donor_fingerprint
from scripts.run_cold_start import donor_bank
from scripts.run_leakage_audit import ROOT, read_cohort


def pretrain(job):
    import torch

    torch.set_num_threads(1)
    target, seed, profile, output, cell, date, cohort, development_only = job
    tier = load_feature_tier(cell)
    frame = read_cohort(Path(cohort), tier)
    if development_only and not set(frame.split).issubset({"train", "val"}):
        raise PermissionError("January donor pretraining accepts development rows only")
    cutoff = pd.Timestamp(date).tz_localize(BA_REPORTING_TIMEZONE[target]).tz_convert(
        "UTC"
    ) - pd.Timedelta(hours=2)
    rows = frame.loc[(frame.ba_id != target) & (frame.timestamp <= cutoff)]
    clients = {ba: history_client(group, tier) for ba, group in rows.groupby("ba_id")}
    if len(clients) != 19 or target in clients:
        raise ValueError("January donor identity is incomplete")
    profile = {**profile, "cohort_sha256": donor_fingerprint(clients)}
    results = {}
    for family in ["pool", "fed"]:
        _, results[family] = donor_bank(
            clients, target, date, seed, family, profile, Path(output) / "cache"
        )
    return {
        "target": target,
        "seed": seed,
        "date": date,
        "uses_approved_past_H1_donor_rows": not development_only,
        "cache_hits": {k: v["cache_hit"] for k, v in results.items()},
    }


if __name__ == "__main__":
    from safegrid.training.resources import cpu_workers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prereg", type=Path, default=ROOT / "configs/prereg_b.yaml")
    parser.add_argument("--freeze", type=Path, default=ROOT / "configs/freeze_b.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/holdout/H1/cold_start")
    parser.add_argument("--workers", type=int, default=cpu_workers())
    parser.add_argument("--approved-cohort", action="store_true")
    args = parser.parse_args()
    require_holdout_authorization("H1", prereg=args.prereg, freeze=args.freeze)
    cold = yaml.safe_load(args.prereg.read_text())["cold_start"]
    profile = cold["donor_profile"]
    source = b"".join(
        (ROOT / path).read_bytes()
        for path in [
            "safegrid/federated/cold_start.py",
            "safegrid/federated/loop.py",
            "safegrid/models/fed_residual_mlp.py",
        ]
    )
    if hashlib.sha256(source).hexdigest() != profile["training_source_sha256"]:
        raise ValueError("Frozen donor training code changed")
    earliest_new_hour = min(
        pd.Timestamp("2025-01-01").tz_localize(BA_REPORTING_TIMEZONE[ba]).tz_convert("UTC")
        for ba in cold["target_bas"]
    )
    dates = cold["H1_onboarding"] if args.approved_cohort else ["2025-01-01"]
    cohort = (
        ROOT / "outputs/holdout/H1/leakage/cohort/cold_start.parquet"
        if args.approved_cohort
        else ROOT / f"outputs/leakage/cohort/{cold['primary_cell']}.parquet"
    )
    jobs = [
        (
            ba,
            seed,
            profile,
            str(args.output),
            cold["primary_cell"],
            date,
            str(cohort),
            not args.approved_cohort,
        )
        for date in dates
        for seed in cold["seeds"]
        for ba in cold["target_bas"]
        if args.approved_cohort
        or pd.Timestamp("2025-01-01").tz_localize(BA_REPORTING_TIMEZONE[ba]).tz_convert("UTC")
        - pd.Timedelta(hours=2)
        < earliest_new_hour
    ]
    print(
        json.dumps(
            {
                "folds": len(jobs),
                "workers": args.workers,
                "scope": (
                    "Approved published donor rows through each onboarding cutoff; no predictions"
                    if args.approved_cohort
                    else "Only cutoffs before the earliest H1 hour in any BA"
                ),
            }
        ),
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(pretrain, job) for job in jobs]
        for number, future in enumerate(as_completed(futures), 1):
            print(
                json.dumps({"completed": number, "total": len(jobs), **future.result()}), flush=True
            )
