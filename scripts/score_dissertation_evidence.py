"""Offline replay of forecast losses, receipt fixtures and scheduling input keys.

This checks preserved predictions and model-to-solver inputs. It does not
independently re-solve the unit-commitment problems or verify an external TSA.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    out = root / "outputs/dissertation_pre_meeting_v1"
    from safegrid.pilot.research_inputs import check_exploratory_calendar

    check_exploratory_calendar(out / "action_bank_index.parquet")
    with np.load(out / "action_bank.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    meta = pd.read_parquet(out / "action_bank_index.parquet")
    recorded = pd.read_parquet(out / "policy_daily.parquet")
    include = meta.study_split.eq("exposed_exploratory").to_numpy()
    selected_meta = meta[include].reset_index(drop=True)
    max_diff, checked = 0.0, 0
    for key in arrays:
        if not key.startswith("policy_"):
            continue
        policy = key[7:]
        choices = arrays[key][include]
        actual = arrays["actuals"][include]
        forecast = arrays["banks"][include][np.arange(include.sum()), choices]
        error = actual - forecast
        loss = (
            (np.maximum(-error, 0) + 5 * np.maximum(error, 0)).sum(axis=1)
            / selected_meta.normalizer
            * 100
        )
        sf = (error > 0.05 * actual.max(axis=1)[:, None]).sum(axis=1)
        computed = selected_meta[["ba_id", "local_day", "scenario"]].copy()
        computed["computed_loss"], computed["computed_sf"] = loss, sf
        original = recorded[recorded.policy.eq(policy)]
        merged = original.merge(
            computed, on=["ba_id", "local_day", "scenario"], validate="one_to_one"
        )
        if len(merged) != len(computed):
            raise AssertionError("Missing forecast records")
        difference = float(abs(merged.loss_pct - merged.computed_loss).max())
        max_diff = max(max_diff, difference)
        if difference > 1e-10 or not (merged.sf5 == merged.computed_sf).all():
            raise AssertionError("Saved forecast-loss or exceedance mismatch")
        checked += len(merged)
    report = {
        "forecast_records_verified": checked,
        "max_abs_forecast_loss_pct_difference": max_diff,
    }
    if (out / "receipt_public_fixture.json").exists():
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        from safegrid.pilot.provenance_control import verify

        fixture = json.loads((out / "receipt_public_fixture.json").read_text())
        p = Ed25519PublicKey.from_public_bytes(bytes.fromhex(fixture["producer_public_key_hex"]))
        r = Ed25519PublicKey.from_public_bytes(bytes.fromhex(fixture["receiver_public_key_hex"]))
        expected = {x["case"]: x["result"] for x in fixture["results"]}
        for record in fixture["records"]:
            result = verify(
                base64.b64decode(record["payload_base64"]),
                record["record"],
                p,
                r,
                fixture["deadline"],
                fixture["minimum_current_version"],
                declared_cached_fallback=record["declared_cached_fallback"],
            )
            if result != expected[record["case"]]:
                raise AssertionError("Receipt replay mismatch")
        report["synthetic_receipt_records_verified"] = len(fixture["records"])
    if (out / "uc_daily.parquet").exists() or (out / "uc_daily_refined.parquet").exists():
        scheduling_file = out / "uc_daily_refined.parquet"
        if not scheduling_file.exists():
            scheduling_file = out / "uc_daily.parquet"
        uc = pd.read_parquet(scheduling_file).drop_duplicates("job_key")
        index = {(r.ba_id, r.local_day, r.scenario): i for i, r in meta.iterrows()}
        for row in uc.itertuples():
            i = index[row.ba_id, row.local_day, row.scenario]
            actual = arrays["actuals"][i] * row.scale_factor
            forecast = (
                actual
                if row.policy == "perfect_foresight_comparator"
                else arrays["banks"][i, row.action] * row.scale_factor
            )
            key = hashlib.sha256(np.asarray([forecast, actual], dtype="<f8").tobytes()).hexdigest()
            if key != row.job_key:
                raise AssertionError("Scheduling input hash mismatch")
        report["scheduling_input_keys_verified"] = len(uc)
        report["scheduling_file"] = scheduling_file.name
        report["scheduling_limit"] = (
            "Checks input identities, not independent re-optimization or dispatch certificates"
        )
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
