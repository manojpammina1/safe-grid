"""Package committed review evidence without raw literature or training outputs.

The experiment ZIP is a separate immutable release asset. This small ZIP uses
canonical Git bytes, records its source commit, and checks every archive entry.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs/review_upload_20261116"



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-name", default="SAFE-GRID-review-evidence-20261116.zip")
    parser.add_argument("--receipt-url", help="Verified upload receipt URL, if available")
    args = parser.parse_args()
    if Path(args.archive_name).name != args.archive_name or not args.archive_name.endswith(".zip"):
        parser.error("--archive-name must be a ZIP filename without a directory")
    dest = DEST / args.archive_name
    if dest.exists():
        raise FileExistsError("Preserve prior archives; choose a new version")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    selections = [
        "README.md",
        "LICENSE",
        "reports/review_20261116",
        "reports/validation_b",
        "reports/holdout_b",
        "reports/benchmark_full",
        "reports/manuscript_review",
        "reports/completed_b_20261111_v3/figures",
        "lit_review",
        "paper/authors.yaml",
        "paper/manuscript_metadata.json",
        "paper/manuscript_citation.bib",
        "paper/README.md",
        "paper/paper_b_template.md",
        "paper/references.bib",
        "benchmark/scorer",
        "benchmark/release_docs",
        "configs/prereg_b.yaml",
        "configs/freeze_b.json",
        "configs/tiers",
        "docs",
        "scripts/build_review_package.py",
        "scripts/render_review_pdf.py",
        "scripts/package_review_evidence.py",
    ]
    raw = subprocess.check_output(["git", "archive", "--format=tar", commit, *selections], cwd=ROOT)
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            if "/cache/" in member.name or "/searches/" in member.name:
                raise ValueError("Third-party literature cache must not be redistributed")
            if member.name.startswith("reports/review_20261116/") and member.name.rsplit("/", 1)[
                -1
            ] in {"github_upload.json", "review_package.json"}:
                continue  # Current archive/upload receipts follow packaging and upload.
            data = tar.extractfile(member).read()
            if (
                args.receipt_url
                and member.name.startswith("reports/review_20261116/")
                and member.name.endswith(".md")
            ):
                data = data.replace(b"](github_upload.json)", ("](" + args.receipt_url + ")").encode())
            contents[member.name] = data
    metadata = {
        "manuscript_title": json.loads(contents["paper/manuscript_metadata.json"])["title"],
        "source_commit": commit,
        "repository": "https://github.com/manojpammina1/safe-grid",
        "review_date": "2026-11-16",
        "experiment_archive": "SAFE-GRID-DA20-private-candidate-v1.zip",
        "experiment_archive_sha256": (
            "a2cafa63843913b6db0421d6e0d9ee588093edcbad1fe98b02161c16454c8964"
        ),
        "receipt_url": args.receipt_url,
        "text_transform": (
            "Operational upload-receipt links resolve to final GitHub file; "
            "no numerical tables transformed"
        ),
        "literature_full_texts_included": False,
        "public_release": False,
    }
    contents["REVIEW_METADATA.json"] = (json.dumps(metadata, indent=2) + "\n").encode()
    manifest = "".join(
        hashlib.sha256(data).hexdigest() + "  " + name + "\n"
        for name, data in sorted(contents.items())
    )
    contents["REVIEW_CHECKSUMS.sha256"] = manifest.encode()
    DEST.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in sorted(contents.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    with ZipFile(dest) as z:
        assert z.testzip() is None
        for line in manifest.splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".zip.sha256").write_text(digest + "  " + dest.name + "\n", encoding="utf-8")
    record = {
        "source_commit": commit,
        "archive": dest.name,
        "bytes": dest.stat().st_size,
        "sha256": digest,
        "files": len(contents),
        "crc_passed": True,
        "all_entry_sha256_verified": True,
        "third_party_full_texts_included": False,
    }
    receipt = (
        DEST / "review_package.json"
        if args.archive_name == parser.get_default("archive_name")
        else dest.with_suffix(".json")
    )
    receipt.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
