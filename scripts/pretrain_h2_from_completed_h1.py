"""Overlap safe January donor fitting with H2 weather downloads after H1 completion.

Only January cutoffs preceding the first H2 hour in every BA are eligible, so
the completed H1 cohort contains every donor row required by the later scorer.
Exact ordered training-input fingerprints decide cache reuse. No prediction is
made, no selection is performed and no H2 demand is opened by this helper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from safegrid.data.holdout import require_holdout_authorization
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.evaluation.frozen_models import verify_registered_inputs
from scripts.pretrain_scoring_donors import pretrain
from scripts.run_leakage_audit import ROOT


def eligible_targets(date, bas, zones):
    starts = {ba: pd.Timestamp(date).tz_localize(zones[ba]).tz_convert("UTC") for ba in bas}
    earliest = min(starts.values())
    return [ba for ba in bas if starts[ba] - pd.Timedelta(hours=2) < earliest]


def main(args):
    require_holdout_authorization(
        "H2", prereg=args.prereg, freeze=args.freeze, h1_receipt=args.h1_receipt
    )
    protocol = yaml.safe_load(args.prereg.read_text())
    verify_registered_inputs(ROOT, protocol)
    cold = protocol["cold_start"]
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
    date = cold["H2_onboarding"][0]
    cohort = ROOT / "outputs/holdout/H1/leakage/cohort/cold_start.parquet"
    targets = eligible_targets(date, cold["target_bas"], BA_REPORTING_TIMEZONE)
    jobs = [
        (ba, seed, profile, str(args.output), cold["primary_cell"], date, str(cohort), False)
        for seed in cold["seeds"]
        for ba in targets
    ]
    print(
        json.dumps(
            {
                "split": "H2",
                "donor_only_folds": len(jobs),
                "workers": args.workers,
                "scope": "Completed H1 donor rows only; no H2 demand opened",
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prereg", type=Path, default=ROOT / "configs/prereg_b.yaml")
    parser.add_argument("--freeze", type=Path, default=ROOT / "configs/freeze_b.json")
    parser.add_argument("--h1-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/holdout/H2/cold_start")
    parser.add_argument("--workers", type=int, default=24)
    main(parser.parse_args())
