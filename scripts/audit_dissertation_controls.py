"""Recompute protocol/input audits without changing the original study."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safegrid.pilot.provenance_control import receipt_experiment
from safegrid.pilot.research_inputs import check_exploratory_calendar, verify_research_inputs


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out = ROOT / "outputs/dissertation_pre_meeting_v1"
    checked = verify_research_inputs(ROOT)
    (out / "verified_frozen_inputs.json").write_text(json.dumps(checked, indent=2))
    check_exploratory_calendar(out / "prepared.parquet")
    check_exploratory_calendar(out / "action_bank_index.parquet")
    inputs = json.loads((out / "input_manifest.json").read_text())
    folder = Path(inputs["source_folder"])
    if not (folder / "hrrr_cache").exists():
        folder = out / "original_pilot_source"
    frame = pd.read_parquet(out / "prepared.parquet")
    frame = frame[frame.study_split.eq("exposed_exploratory")].copy()
    origins = sorted(
        {(pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y%m%d") for day in frame.local_day}
    )
    source = pd.concat(
        [pd.read_parquet(folder / "hrrr_cache" / f"{day}_stale.parquet") for day in origins]
    )
    source = (
        source[source.cycle.eq(6)]
        .drop_duplicates(["ba_id", "valid_time_utc"])
        .set_index(["ba_id", "valid_time_utc"])
    )
    idx = pd.MultiIndex.from_arrays([frame.ba_id, frame.timestamp])
    selected = pd.to_datetime(source.issue_time_utc.reindex(idx).to_numpy(), utc=True)
    intended = pd.to_datetime(frame.local_day, utc=True) - pd.Timedelta(hours=18)
    result = {
        "rows": len(frame),
        "selected_older_issuance": int((selected < intended.to_numpy()).sum()),
        "selected_newer_issuance": int((selected > intended.to_numpy()).sum()),
        "issue_after_deadline": int((selected > pd.DatetimeIndex(frame.forecast_origin_utc)).sum()),
        "missing_before_fill": int(selected.isna().sum()),
    }
    (out / "legacy_cached_issuance_audit.json").write_text(json.dumps(result, indent=2))
    with np.load(out / "action_bank.npz") as data:
        g, e, b = data["policy_coupled_gate"], data["policy_evidence_only_gate"], data["banks"]
    meta = pd.read_parquet(out / "action_bank_index.parquet")
    include = meta.study_split.eq("exposed_exploratory").to_numpy()
    delta = np.max(abs(b[np.arange(len(g)), g] - b[np.arange(len(e)), e]), axis=1)
    result = {
        "different_actions_all_splits": int((g != e).sum()),
        "different_forecasts_all_splits": int((delta > 1e-9).sum()),
        "max_forecast_difference_mw": float(delta.max()),
        "different_actions_exposed": int(((g != e) & include).sum()),
        "different_forecasts_exposed": int(((delta > 1e-9) & include).sum()),
    }
    (out / "sensitivity_ablation_identity.json").write_text(json.dumps(result, indent=2))
    if not (out / "receipt_public_fixture.json").exists():
        (out / "receipt_public_fixture.json").write_text(
            json.dumps(receipt_experiment(True), indent=2)
        )
    if not (out / "execution_notes.json").exists():
        versions = {}
        for name in [
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "lightgbm",
            "pyomo",
            "highspy",
            "cryptography",
            "eccodes",
        ]:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "UNKNOWN: not installed"
        result = {
            "actual_run_start_utc": inputs["created_utc"],
            "current_config_sha256": sha(ROOT / "configs/dissertation_pre_meeting_v1.json"),
            "runtime": versions,
            "status": "iterative exploratory controls; no prospective preregistration claim",
            "uc_initialization": "fixed pinned benchmark demand, never evaluation actuals",
        }
        (out / "execution_notes.json").write_text(json.dumps(result, indent=2))
    print("Frozen-input, issuance, ablation and receipt audits completed")


if __name__ == "__main__":
    main()
