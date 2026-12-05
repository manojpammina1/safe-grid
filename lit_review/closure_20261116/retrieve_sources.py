"""Retrieve priority sources without treating a download as a reading decision.

Third-party source bytes remain in the ignored literature cache. This manifest
records URLs, responses and hashes; it never asserts full-text inspection.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / "lit_review/cache/closure_20261116"
PRIORITY = [
    0,
    28,
    63,
    71,
    82,
    104,
    108,
    114,
    121,
    129,
    133,
    137,
    139,
    148,
    152,
    186,
    202,
    204,
    205,
    208,
    209,
    211,
    223,
    225,
    232,
    252,
    260,
    262,
    264,
    271,
    274,
    276,
    280,
]
HEADERS = {"User-Agent": "SAFE-GRID-evidence-review/1.0 (research source verification)"}


def save_response(url, destination, *, expect_pdf=False):
    record = {"url": url, "checked_date": "2026-11-16"}
    try:
        r = requests.get(url, headers=HEADERS, timeout=(15, 45))
        record.update(
            status=r.status_code,
            final_url=r.url,
            content_type=r.headers.get("content-type"),
            bytes=len(r.content),
        )
        if r.status_code != 200:
            return record
        if expect_pdf and not r.content.startswith(b"%PDF"):
            record["failure"] = "response is not a PDF"
            return record
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(r.content)
        record.update(
            cache_path=destination.relative_to(ROOT).as_posix(),
            sha256=hashlib.sha256(r.content).hexdigest(),
        )
    except requests.RequestException as exc:
        record["failure"] = str(exc)[:240]
    return record


def retrieve(item):
    key, row, meta = item
    out = {
        "key": key,
        "title": row["title"],
        "doi_or_url": row["doi_or_url"],
        "publication_date_indexed": meta.get("publication_date"),
        "attempts": [],
    }
    doi = row["doi_or_url"].replace("https://doi.org/", "")
    if doi.startswith("10."):
        out["metadata"] = save_response(
            "https://api.crossref.org/works/" + quote(doi, safe="/"),
            CACHE / (key + ".crossref.json"),
        )
    urls = []
    for loc in meta.get("locations", []):
        if loc.get("pdf_url"):
            urls.append(loc["pdf_url"])
    for url in dict.fromkeys(urls):
        if url.startswith("http://arxiv.org/"):
            url = url.replace("http://", "https://", 1)
        got = save_response(url, CACHE / (key + ".pdf"), expect_pdf=True)
        out["attempts"].append(got)
        if got.get("sha256"):
            break
    if not urls:
        out["retrieval_status"] = (
            "No open PDF URL in indexed locations; publisher/manual search required"
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--indices", nargs="*", type=int)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    metadata = json.loads(
        (ROOT / "lit_review/searches/deduplicated.json").read_text(encoding="utf-8")
    )
    lookup = {m["id"].rsplit("/", 1)[-1]: m for m in metadata}
    with (ROOT / "lit_review/screening_log.csv").open(encoding="utf-8") as f:
        pending = [r for r in csv.DictReader(f) if r["decision"] == "candidate_pending_manual"]
    selected = [pending[i] for i in (args.indices or PRIORITY)]
    items = [(r["key"], r, lookup.get(r["key"], {})) for r in selected]
    manifest_path = HERE / "retrieval_manifest.json"
    prior = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    merged = {r["key"]: r for r in prior}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for item in pool.map(retrieve, items):
            merged[item["key"]] = item
            manifest_path.write_text(
                json.dumps(list(merged.values()), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(
                json.dumps(
                    {
                        "key": item["key"],
                        "pdf": any(a.get("sha256") for a in item["attempts"]),
                        "metadata_status": item.get("metadata", {}).get("status"),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
