"""Verify every archived digest and replay scores from a relocated local copy.

This checks saved predictions and solver inputs, not independent model training
or re-optimization. The source pilot folder is not used by this replay.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "reports/dissertation_pre_meeting_20261204"


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    receipt = json.loads((REVIEW / "archive_receipt.json").read_text())
    archive_path = Path(receipt["path"])
    if file_hash(archive_path) != receipt["sha256"]:
        raise ValueError("Archive checksum mismatch")
    suffix = "" if receipt.get("revision", 1) == 1 else f"_v{receipt['revision']}"
    replay_root = ROOT / f"outputs/dissertation_archive_replay_20261204{suffix}"
    required = {
        "scripts/score_dissertation_evidence.py",
        "configs/dissertation_pre_meeting_v1.json",
        *{
            "outputs/dissertation_pre_meeting_v1/" + name
            for name in [
                "action_bank.npz",
                "action_bank_index.parquet",
                "policy_daily.parquet",
                "receipt_public_fixture.json",
                "uc_daily_refined.parquet",
                "uc_daily.parquet",
            ]
        },
    }
    manifest_name = "reports/dissertation_pre_meeting_20261204/evidence_manifest.json"
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        for name in names:
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or ":" in name or "\\" in name:
                raise ValueError("Unsafe archive member")
        if len(names) != len(archive.namelist()) or len(names) != receipt["file_count"]:
            raise ValueError("Duplicate or missing archive entries")
        if archive.testzip() is not None:
            raise ValueError("Archive CRC check failed")
        manifest = json.loads(archive.read(manifest_name))["files"]
        if names != set(manifest) | {manifest_name}:
            raise ValueError("Manifest/member mismatch")
        for name, expected in manifest.items():
            with archive.open(name) as handle:
                observed = hashlib.file_digest(handle, "sha256").hexdigest()
            if expected != observed:
                raise ValueError("Member checksum mismatch: " + name)
        required |= {n for n in names if n.startswith("safegrid/") and n.endswith(".py")}
        if not required.issubset(names):
            raise ValueError("Offline replay inputs missing")
        for name in sorted(required):
            destination = replay_root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if file_hash(destination) != manifest[name]:
                    raise ValueError(
                        "Existing replay file differs; retain it and use a new destination"
                    )
            else:
                with archive.open(name) as source, destination.open("wb") as output:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
    replay_result = replay_root / "offline_verification.json"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(replay_root / "scripts/score_dissertation_evidence.py"),
            "--root",
            str(replay_root),
            "--output",
            str(replay_result),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    replay = json.loads(result.stdout)
    if replay.get("scheduling_input_keys_verified") != 3811:
        raise ValueError("Relocated replay did not verify all 3811 scheduling inputs")
    report = {
        "archive_sha256": receipt["sha256"],
        "archive_crc_passed": True,
        "manifest_member_hashes_verified": len(manifest),
        "replay_files_relocated": len(required),
        "offline_score_replay": replay,
        "limits": (
            "No original pilot folder used for replay. No independent model retraining, "
            "UC re-optimization, historical receipt certification or prospective scoring."
        ),
        "verification_timing": (
            "Post-archive verification; this receipt is stored beside, not inside, the ZIP."
        ),
    }
    (REVIEW / "archive_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
