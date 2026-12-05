"""Check frozen model/cohort identities before the exploratory controls run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def require_sha256(path, expected):
    path = Path(path)
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Frozen input hash mismatch: {path}")
    return actual


def verify_research_inputs(root):
    checked = {}
    for cell in ["dfout_wfcst", "dfout_wnone"]:
        directory = root / f"outputs/frozen_models/main/{cell}/local_lgbm/seed0"
        receipt = json.loads((directory / "receipt.json").read_text())
        for path, expected in [
            (directory / "model.joblib", receipt["model_sha256"]),
            (root / f"outputs/leakage/cohort/{cell}.parquet", receipt["cohort_sha256"]),
            (root / "configs/prereg_b.yaml", receipt["prereg_sha256"]),
        ]:
            checked[str(path.relative_to(root))] = require_sha256(path, expected)
    reference = root / "benchmark/pglib_uc_reference"
    manifest = json.loads((reference / "source_manifest.json").read_text())
    for relative, record in manifest["files"].items():
        checked[str((reference / relative).relative_to(root))] = require_sha256(
            reference / relative, record["sha256"]
        )
    return checked


def check_exploratory_calendar(path):
    """Project date metadata first; reject any unapproved date before targets open."""
    import pandas as pd

    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs/dissertation_pre_meeting_v1.json").read_text())
    allowed = set()
    for start, end in config["exposed_evaluation_windows"]:
        for day in pd.date_range(start, end):
            if day.year not in (2025, 2026):
                raise PermissionError("This exploratory runner cannot open a future holdout")
            allowed.add(day.strftime("%Y-%m-%d"))
    for month in config["development_months"]:
        for day in range(config["development_days"][0], config["development_days"][1] + 1):
            allowed.add(f"2024-{month:02}-{day:02}")
    index = pd.read_parquet(path, columns=["local_day"])
    unapproved = set(index.local_day.astype(str)) - allowed
    if unapproved:
        raise PermissionError(
            "Unapproved evaluation dates; target values remain sealed: "
            + ", ".join(sorted(unapproved)[:5])
        )
