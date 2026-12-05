"""Integrity-checked, reproducible ZIP packaging for a prepared candidate."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def package_candidate(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Write the ZIP outside the candidate directory")
    if output.exists():
        raise FileExistsError("Retain existing archives; choose a new output filename")
    expected = {}
    for line in (root / "CHECKSUMS.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid candidate manifest path: {name}")
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Candidate checksum mismatch: {name}")
        expected[name] = path
    files = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    if set(files) != set(expected) | {"CHECKSUMS.sha256"}:
        raise ValueError("Candidate has unlisted files; do not package a modified export")
    groups = {}
    for name, path in files.items():
        key = name.split("/")[0] if "/" in name else "root_metadata"
        row = groups.setdefault(key, {"files": 0, "bytes": 0})
        row["files"] += 1
        row["bytes"] += path.stat().st_size
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(
        output, "x", compression=ZIP_DEFLATED, compresslevel=6, allowZip64=True
    ) as archive:
        for name, path in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = ZIP_DEFLATED
            with (
                archive.open(info, "w", force_zip64=True) as destination,
                path.open("rb") as source,
            ):
                while chunk := source.read(1024 * 1024):
                    destination.write(chunk)
    with output.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {
        "groups": groups,
        "uncompressed_bytes": sum(r["bytes"] for r in groups.values()),
        "archive_bytes": output.stat().st_size,
        "archive_sha256": digest,
        "archive_files": len(files),
        "proposed_upload_files": 1,
        "default_zenodo_limit_bytes": 50_000_000_000,
        "default_zenodo_max_files": 100,
        "within_default_volume_limit": output.stat().st_size <= 50_000_000_000,
        "limits_verified_date": "2026-11-11",
        "limits_source": "https://help.zenodo.org/docs/deposit/manage-files/",
        "published_or_uploaded": False,
    }
