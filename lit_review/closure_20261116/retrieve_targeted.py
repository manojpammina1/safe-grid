"""Record targeted primary-source lookups and local-only source snapshots."""

import argparse
import concurrent.futures
import json
import sys

from retrieve_sources import CACHE, HERE, save_response

SOURCES = {
    "surge_model_card": "https://huggingface.co/Tylerbry1/surge-fm-v3/resolve/92e3f180d8bad6864ce1d24ec4f05ac5d2f0f309/README.md",
    "surge_commit": "https://huggingface.co/api/models/Tylerbry1/surge-fm-v3/revision/92e3f180d8bad6864ce1d24ec4f05ac5d2f0f309",
    "surge_repo": "https://api.github.com/repos/tylergibbs1/surge",
    "tang_crossref": "https://api.crossref.org/works/10.1016/j.apenergy.2023.120860",
    "tang_openalex": "https://api.openalex.org/works/https://doi.org/10.1016/j.apenergy.2023.120860",
    "tang_semantic": "https://api.semanticscholar.org/graph/v1/paper/DOI:10.1016/j.apenergy.2023.120860?fields=title,authors,year,openAccessPdf,url",
    "tang_publisher": "https://www.sciencedirect.com/science/article/pii/S0306261923002246",
    "battery_eia_record": "https://zenodo.org/api/records/24037820",
    "portfolio_record": "https://zenodo.org/api/records/23335491",
    "kaljevic_arxiv": "https://arxiv.org/abs/2610.07232",
    "hertel_arxiv": "https://arxiv.org/abs/2607.15705",
    "pendyala_arxiv": "https://arxiv.org/abs/2609.06656",
    "national_transfer_arxiv": "https://arxiv.org/abs/2310.15555",
}


def get(item):
    key, url = item
    return {"key": key, **save_response(url, CACHE / (key + ".source"))}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    if args.archive:
        source = json.loads((CACHE / "battery_eia_record.source").read_text(encoding="utf-8"))
        archive = next(f for f in source["files"] if f["key"].endswith(".zip"))
        row = {
            "key": "battery_eia_archive",
            **save_response(archive["links"]["self"], CACHE / archive["key"]),
        }
        (HERE / "archive_retrieval.json").write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(row), flush=True)
        raise SystemExit(0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        out = list(pool.map(get, SOURCES.items()))
    (HERE / "targeted_retrieval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for r in out:
        print(json.dumps({k: r.get(k) for k in ["key", "status", "bytes", "failure"]}), flush=True)
