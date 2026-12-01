"""Publish only the benchmark archive expressly approved on 30 November 2026.

The working research repository stays private. No other local files are sent.
Credentials are reused in memory through the existing Git credential helper.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import quote, urlsplit
from zipfile import ZipFile

from github_review_upload import API, checked, session

ROOT = Path(__file__).resolve().parents[1]
OWNER = "sai-kalyani-22"
NAME = "SAFE-GRID-benchmark"
REPOSITORY = f"{OWNER}/{NAME}"
EXPECTED_SHA = "a2cafa63843913b6db0421d6e0d9ee588093edcbad1fe98b02161c16454c8964"
ARCHIVE = ROOT / "outputs/SAFE-GRID-DA20-private-candidate-v1.zip"
OUT = ROOT / "reports/submission_20261130"
REPO_URL = f"https://github.com/{REPOSITORY}"
RELEASE_URL = REPO_URL + "/releases/tag/v1.0.0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish-approved", action="store_true")
    args = parser.parse_args()
    if not args.publish_approved:
        parser.error("Publishing requires the explicit --publish-approved action")
    with ARCHIVE.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != EXPECTED_SHA:
        raise ValueError("The approved immutable archive has changed")
    with ZipFile(ARCHIVE) as z:
        if any("/cache/" in n or "/searches/" in n or n.endswith("/.env") for n in z.namelist()):
            raise ValueError("Unexpected non-benchmark material in the archive")
    s = session()
    me = checked(s.get(API + "/user", timeout=30))
    if me["login"] != OWNER:
        raise RuntimeError("The authenticated account does not own the approved destination")
    root = API + "/repos/" + REPOSITORY
    existing = s.get(root, timeout=30)
    if existing.status_code != 404:
        raise RuntimeError("Destination already exists; inspect rather than overwrite it")
    repo = checked(
        s.post(
            API + "/user/repos",
            json={
                "name": NAME,
                "description": (
                    "Frozen data, predictions and standalone scoring for the Safe-Grid "
                    "research manuscript"
                ),
                "private": False,
                "auto_init": False,
                "has_issues": True,
                "has_wiki": False,
                "has_projects": False,
            },
            timeout=60,
        )
    )
    if repo["private"] or repo["full_name"] != REPOSITORY:
        raise RuntimeError("Unexpected repository visibility or destination")
    readme = f"""SAFE-GRID benchmark data and scoring

This repository publishes the frozen evaluation artifact accompanying the
manuscript Safe-Grid: Input Timing and Cold-Start Transfer in Day-Ahead Load
Forecasting. The article is a manuscript in preparation, not an accepted paper.

Authors, in order: Sai Kalyani Rachapalli; Siddhartha Patnala; Manoj Pammina.

Download the dataset, predictions and standalone scorer:
{RELEASE_URL}

Archive: {ARCHIVE.name}
Bytes: {ARCHIVE.stat().st_size}
SHA-256: {EXPECTED_SHA}

The artifact contains 20 U.S. balancing authorities: hourly task data, warmup,
exact forecast origins and evaluation indexes, normalization, saved predictions,
analysis tables, source provenance and a standalone scorer. Training covers
2022-01-08 to 2023-12-31; validation is 2024; primary evaluation is 2025;
robustness covers January-October 2026. Scoring does not train or select models.

Use the scorer README and pinned protocol.yaml inside the archive. Numerical
acceptance reproduced 225 baseline entries and 28 analysis tables; 1,485 summary
metrics agreed at six decimal places. This is reproduction from saved
predictions, not independent model retraining.

The archive retains its original filename and bytes, including historical
private-candidate and author-placeholder fields. PUBLIC_RELEASE_STATUS.json
supersedes only publication status and author credit. It does not alter data,
predictions, protocol choices, checksums or the original execution record.

The input archive is PUDL Raw EIA Form 930 version 99.0.0:
https://doi.org/10.5281/zenodo.23856424
That DOI identifies the upstream input, not this derived benchmark.
Weather sources are NOAA HRRR and NOAA/NCEI LCD/GHCNh.

Retain the source-specific terms and attribution in LICENSES.md inside the
archive. The scorer is Apache-2.0. No new blanket licence is assigned to
upstream data or to the combined dataset by this deposit. The historical
licence notice records the pre-release review stage; the author's explicit
publication approval on 2026-11-30 supersedes its pending-publication status.

No third-party literature full texts are included. This public repository
contains the approved benchmark and its metadata, not the private working
research repository or the complete training implementation.
"""
    citation = f"""cff-version: 1.2.0
message: >-
  Please cite this research dataset deposit; the associated article is a manuscript
  in preparation.
title: 'SAFE-GRID-DA20: input-timing and cold-start evaluation artifact'
type: dataset
version: '1.0.0'
date-released: '2026-11-30'
url: '{RELEASE_URL}'
authors:
  - family-names: Rachapalli
    given-names: Sai Kalyani
  - family-names: Patnala
    given-names: Siddhartha
  - family-names: Pammina
    given-names: Manoj
"""
    publication = {
        "repository": REPOSITORY,
        "release": RELEASE_URL,
        "public_release": True,
        "author_approval_date": "2026-11-30",
        "author_approval_source": (
            "Author selected: Publish the existing benchmark publicly on GitHub"
        ),
        "archive": ARCHIVE.name,
        "sha256": EXPECTED_SHA,
        "bytes": ARCHIVE.stat().st_size,
        "authors": ["Sai Kalyani Rachapalli", "Siddhartha Patnala", "Manoj Pammina"],
        "historical_archive_bytes_unchanged": True,
        "source_repository_visibility_changed": False,
        "journal_acceptance_or_submission_claimed": False,
        "benchmark_doi": None,
    }
    files = {
        "README.txt": readme.encode(),
        "CITATION.cff": citation.encode(),
        "PUBLIC_RELEASE_STATUS.json": (json.dumps(publication, indent=2) + "\n").encode(),
    }
    for name, data in files.items():
        checked(
            s.put(
                root + "/contents/" + quote(name, safe=""),
                json={
                    "message": "Document the approved public benchmark deposit",
                    "content": base64.b64encode(data).decode(),
                },
                timeout=60,
            )
        )
    release = checked(
        s.post(
            root + "/releases",
            json={
                "tag_name": "v1.0.0",
                "name": "Safe-Grid benchmark data and scoring v1.0.0",
                "body": (
                    "Author-approved public benchmark deposit. The immutable archive supplies "
                    "data, predictions, exact evaluation indexes, provenance and standalone "
                    "scoring. See README.txt and PUBLIC_RELEASE_STATUS.json for authorship "
                    "and interpretation of historical draft fields. The associated "
                    "manuscript is not an accepted publication."
                ),
                "draft": True,
                "prerelease": False,
            },
            timeout=60,
        )
    )
    endpoint = release["upload_url"].split("{", 1)[0]
    if urlsplit(endpoint).hostname != "uploads.github.com":
        raise RuntimeError("Unexpected upload endpoint")
    assets = []
    for path in [ARCHIVE, ARCHIVE.with_suffix(".zip.sha256")]:
        with path.open("rb") as stream:
            asset = checked(
                s.post(
                    endpoint + "?name=" + quote(path.name, safe=""),
                    data=stream,
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Content-Length": str(path.stat().st_size),
                    },
                    timeout=(30, 1200),
                )
            )
        with path.open("rb") as stream:
            local_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if asset.get("digest") != "sha256:" + local_hash or asset["size"] != path.stat().st_size:
            raise RuntimeError(
                "Uploaded asset failed size/digest verification; leave release draft"
            )
        assets.append(
            {k: asset.get(k) for k in ["name", "size", "digest", "state", "browser_download_url"]}
        )
        print(json.dumps({"uploaded": path.name, "server_sha256_verified": True}), flush=True)
    release = checked(
        s.patch(root + f"/releases/{release['id']}", json={"draft": False}, timeout=60)
    )
    public = s.get(root + "/releases/tags/v1.0.0", timeout=30)
    if not public.ok or public.json()["draft"]:
        raise RuntimeError("Public release state was not verified")
    # Check public access without the authenticated session or credential headers.
    import requests

    unauthenticated = requests.get(root + "/releases/tags/v1.0.0", timeout=30)
    if not unauthenticated.ok or unauthenticated.json().get("draft"):
        raise RuntimeError("Release was not accessible without authentication")
    publication.update(
        {
            "release_id": release["id"],
            "release_url": release["html_url"],
            "assets": assets,
            "unauthenticated_access_verified": True,
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "public_benchmark_release.json").write_text(
        json.dumps(publication, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(publication, indent=2), flush=True)


if __name__ == "__main__":
    main()
