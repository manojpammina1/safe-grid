"""Package completed local evidence without modifying protected studies or pushing.

The local ZIP excludes third-party full texts and private keys. It includes
frozen predictors and registered train/validation inputs for offline replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/dissertation_pre_meeting_v1"
REVIEW = ROOT / "reports/dissertation_pre_meeting_20261204"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", type=int, default=1)
    args = parser.parse_args()
    if args.revision < 1:
        raise ValueError("Positive revision required")
    suffix = "" if args.revision == 1 else f"_v{args.revision}"
    archive_path = OUT.parent / f"SAFE_GRID_Pre_Meeting_Evidence_20261204{suffix}.zip"
    if archive_path.exists():
        raise RuntimeError("Archive exists; retain it and select a versioned destination")
    if (REVIEW / "archive_receipt.json").exists():
        previous = json.loads((REVIEW / "archive_receipt.json").read_text()).get("revision", 1)
        for name in ["archive_receipt", "archive_verification", "evidence_manifest"]:
            source = REVIEW / f"{name}.json"
            preserved = REVIEW / f"{name}_v{previous}.json"
            if source.exists() and not preserved.exists():
                shutil.copyfile(source, preserved)
    if (
        not (OUT / "uc_daily_refined.parquet").exists()
        or not (REVIEW / "Safe_Grid_Advisor_Brief.pdf").exists()
    ):
        raise RuntimeError("Complete scheduling and the reviewed dossier before packaging")
    before = json.loads((OUT / "results_preservation_before.json").read_text())
    after = {
        str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
        for p in sorted((ROOT / "results").rglob("*"))
        if p.is_file()
    }
    if before != after:
        raise RuntimeError("Protected results changed; investigate before packaging")
    old = json.loads(
        (ROOT / "paper/submission_applied_energy/protected_evidence_snapshot.json").read_text()
    )
    if digest(ROOT / "configs/prereg_b.yaml") != old["prereg_sha256"]:
        raise RuntimeError("Original preregistration changed")
    (REVIEW / "preservation_check.json").write_text(
        json.dumps(
            {
                "results_files": len(after),
                "all_results_unchanged": True,
                "original_preregistration_unchanged": True,
            },
            indent=2,
        )
    )
    external = Path(json.loads((OUT / "input_manifest.json").read_text())["source_folder"])
    initial_source_hashes = json.loads((OUT / "input_manifest.json").read_text())["sources"]
    for name, expected in initial_source_hashes.items():
        if digest(external / name) != expected:
            raise RuntimeError("Original pilot source changed: " + name)
    original_hashes = {}
    for path in sorted(external.glob("*")):
        if path.is_file() and path.suffix in [".py", ".md", ".csv"]:
            original_hashes[path.name] = digest(path)
    for path in sorted((external / "hrrr_cache").glob("*.parquet")):
        original_hashes["hrrr_cache/" + path.name] = digest(path)
        dest = OUT / "original_pilot_source/hrrr_cache" / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(path, dest)
    (REVIEW / "original_pilot_hashes.json").write_text(json.dumps(original_hashes, indent=2))
    source_paths = [
        *sorted((ROOT / "safegrid").rglob("*.py")),
        *sorted((ROOT / "scripts").glob("*dissertation*.py")),
        ROOT / "tests/test_dissertation_controls.py",
        ROOT / "pyproject.toml",
        ROOT / "configs/dissertation_pre_meeting_v1.json",
        ROOT / "configs/dissertation_prospective_draft.json",
        ROOT / "configs/dissertation_uc_refinement.json",
        ROOT / "docs/dissertation/novelty_controls_20261204.json",
        ROOT / "README.md",
        ROOT / ".gitignore",
        ROOT / "LICENSE",
        ROOT / "CITATION.cff",
        ROOT / "configs/prereg_b.yaml",
        ROOT / "docs/dissertation/CONTROL_EXPERIMENTS_README.txt",
    ]
    for cell in ["dfout_wfcst", "dfout_wnone"]:
        source_paths.append(ROOT / f"outputs/leakage/cohort/{cell}.parquet")
        source_paths.extend(
            ROOT / f"outputs/frozen_models/main/{cell}/local_lgbm/seed0/{name}"
            for name in ["model.joblib", "receipt.json"]
        )
        for arm in ["local", "centralized"]:
            source_paths.extend(
                ROOT / f"outputs/frozen_models/main/{cell}/{arm}/seed0/{name}"
                for name in ["model.joblib", "receipt.json"]
            )
    dates = pd.read_parquet(OUT / "prepared.parquet", columns=["local_day"]).local_day.unique()
    for day in dates:
        origin = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y%m%d")
        for suffix in [".parquet", ".json"]:
            source = ROOT / "data/raw/hrrr/points" / (origin + suffix)
            if source.exists():
                source_paths.append(source)
    source_paths.append(ROOT / "data/raw/noaa/isd-history-approved-20261110.csv")
    # Include frozen inference/feature helpers needed to replay predictions.
    source_paths += [
        ROOT / "safegrid/evaluation/frozen_models.py",
        ROOT / "safegrid/features/weather.py",
        ROOT / "safegrid/models/lightgbm_model.py",
        ROOT / "safegrid/models/fed_residual_mlp.py",
    ]
    source_paths += [p for p in (ROOT / "benchmark/pglib_uc_reference").rglob("*") if p.is_file()]
    inputs = [
        p
        for p in OUT.rglob("*")
        if p.is_file()
        and "literature_cache" not in p.parts
        and "__pycache__" not in p.parts
        and p.suffix not in [".pyc", ".zip"]
    ]
    files = sorted(set(source_paths + inputs + [p for p in REVIEW.rglob("*") if p.is_file()]))
    manifest_path = REVIEW / "evidence_manifest.json"
    files = [
        p
        for p in files
        if p
        not in [
            manifest_path,
            REVIEW / "archive_receipt.json",
            REVIEW / "archive_verification.json",
        ]
    ]
    manifest = {
        "status": "local exploratory review archive; not a public dataset release",
        "files": {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in files},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if archive_path.exists():
        raise RuntimeError("Archive already exists; preserve it and select a versioned destination")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files + [manifest_path]:
            archive.write(path, str(path.relative_to(ROOT)))
    receipt = {
        "path": str(archive_path.resolve()),
        "bytes": archive_path.stat().st_size,
        "sha256": digest(archive_path),
        "file_count": len(files) + 1,
        "uploaded": False,
        "revision": args.revision,
        "archive_filename": archive_path.name,
    }
    (REVIEW / "archive_receipt.json").write_text(json.dumps(receipt, indent=2))
    (REVIEW / f"archive_receipt_v{args.revision}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
