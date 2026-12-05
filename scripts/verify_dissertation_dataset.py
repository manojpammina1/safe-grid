"""Verify all ten 2022-2026 raw demand archives against public deposit metadata."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs/dissertation_pre_meeting_v1"
    url = "https://zenodo.org/api/records/23856424"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    record = response.json()
    (out / "verified_zenodo_record.json").write_text(json.dumps(record, indent=2))
    available = {item["key"]: item for item in record["files"]}
    checks = []
    for year in range(2022, 2027):
        for half in [1, 2]:
            name = f"eia930-{year}half{half}.zip"
            path = root / "data/raw/eia930/zenodo-23856424" / name
            with path.open("rb") as handle:
                md5 = hashlib.file_digest(handle, "md5").hexdigest()
            with path.open("rb") as handle:
                sha = hashlib.file_digest(handle, "sha256").hexdigest()
            resource = available[name]
            if (
                md5 != resource["checksum"].removeprefix("md5:")
                or path.stat().st_size != resource["size"]
            ):
                raise ValueError(f"Public archive identity mismatch: {name}")
            checks.append(
                {
                    "file": name,
                    "provider_md5": md5,
                    "sha256": sha,
                    "bytes": path.stat().st_size,
                    "matches_public_deposit": True,
                }
            )
    result = {
        "record_url": "https://zenodo.org/records/23856424",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "title": record["metadata"]["title"],
        "version": record["metadata"].get("version"),
        "doi": record.get("doi"),
        "checks": checks,
        "scope": ("byte identity of frozen archives, not first-publication vintage or ingestion"),
    }
    (out / "dataset_source_verification.json").write_text(json.dumps(result, indent=2))
    print("Public dataset archive checks passed:", len(checks), result["doi"], result["version"])


if __name__ == "__main__":
    main()
