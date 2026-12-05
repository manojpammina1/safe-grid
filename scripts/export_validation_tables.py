"""Preserve small validation evidence tables in Git; never export holdout targets."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def export():
    mapping = {}
    groups = {
        "outputs/leakage/tables": [
            "analysis_protocol.json",
            "common_cohort_coverage.csv",
            "per_ba.csv",
            "per_ba_seed.csv",
            "leakage_ladder.csv",
            "effects.csv",
            "claim_inflation.csv",
            "df_quality_counts.csv",
            "training_budgets.csv",
            "selection_budgets.csv",
            "frozen_settings.json",
            "compute_summary.json",
        ],
        "outputs/cold_start/val": [
            "selected_settings.json",
            "per_ba.csv",
            "per_ba_ratios.csv",
            "decomposition.csv",
            "v4_original_secondary.csv",
            "bytes.csv",
            "donor_budgets.csv",
            "hybrid_control_per_fold.csv",
            "hybrid_control_per_ba.csv",
            "hybrid_control_summary.csv",
            "hybrid_control_protocol.json",
            "frozen_choices.json",
            "per_ba_characteristics.csv",
            "descriptive_associations.csv",
            "characteristics_protocol.json",
        ],
        "outputs/leakage_primary_sensitivity": [
            "cohort/manifest.json",
            "sensitivity_design.json",
            "cohort_coverage.csv",
            "cohort_drop_reasons.csv",
            "per_ba_seed.csv",
            "per_ba.csv",
            "summary.csv",
            "compute_summary.json",
        ],
    }
    for folder, names in groups.items():
        kind = (
            "primary_coverage"
            if "sensitivity" in folder
            else "leakage"
            if "leakage" in folder
            else "cold_start"
        )
        for name in names:
            mapping[f"{folder}/{name}"] = f"{kind}/{name}"
    mapping.update(
        {
            "outputs/publication/eia930-v5-validation-gate.json": "v5_gate.json",
            "outputs/cold_start_gate/val/gate_per_ba.csv": "cold_start_gate_per_ba.csv",
            "outputs/cold_start_gate/val/gate_summary.json": "cold_start_gate_summary.json",
            "data/processed/eia930_v5_t0_coverage.json": "timestamp_coverage.json",
            "data/processed/eia930_v5_weather_approved_coverage.json": "weather_coverage.json",
            "data/processed/eia930_v5_hrrr_forecasts.coverage.json": "hrrr_coverage.json",
            "data/raw/hrrr/availability_summary.json": "hrrr_availability.json",
            "data/raw/hrrr/spot_checks.json": "hrrr_spot_checks.json",
            "outputs/results_integrity_20261111.json": "results_integrity.json",
            "outputs/novelty_environment.json": "environment.json",
            "outputs/novelty-tests-20261111.txt": "pytest.txt",
            "outputs/validation_verification.json": "prediction_verification.json",
            "outputs/unit_check_and_exposure_log.json": "unit_check_and_exposure_log.json",
        }
    )
    destination = ROOT / "reports/validation_b"
    records = []
    for source, relative in mapping.items():
        path = ROOT / source
        if not path.is_file():
            raise FileNotFoundError(f"Complete validation first: {source}")
        target = destination / relative
        source_digest = sha256(path)
        payload = path.read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(payload).hexdigest()
        if target.exists() and sha256(target) != digest:
            raise FileExistsError(
                f"Retain the existing evidence and choose a fresh export: {target}"
            )
        records.append(
            {
                "source": source,
                "path": target.relative_to(ROOT).as_posix(),
                "sha256": digest,
                "source_sha256": source_digest,
                "bytes": len(payload),
                "source_bytes": path.stat().st_size,
            }
        )
    manifest = destination / "SOURCE_MANIFEST.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["files"] != records:
            raise FileExistsError("The existing export manifest describes different artifacts")
        print(json.dumps({"verified_existing_export": str(destination), "files": len(records)}))
        return
    for record in records:
        target = ROOT / record["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes((ROOT / record["source"]).read_bytes().replace(b"\r\n", b"\n"))
        assert sha256(target) == record["sha256"]
    manifest.write_bytes(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "Local-calendar validation 2024 only; H1/H2 coverage is metadata only",
                "text_export": "LF-normalized copies; source_sha256 binds original output bytes",
                "files": records,
            },
            indent=2,
        ).encode("utf-8")
    )
    print(
        json.dumps(
            {
                "export": str(destination),
                "files": len(records),
                "bytes": sum(record["bytes"] for record in records),
            }
        )
    )


if __name__ == "__main__":
    export()
