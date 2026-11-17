"""Merge explicit inspected notes and title-screen decisions; never infer reading.

The 744-record search is a bounded evidence map. Title-screened background
records are NOT full-text exclusions and do not support absence claims.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIT = ROOT / "lit_review"
HERE = Path(__file__).resolve().parent
CACHE = LIT / "cache/closure_20261116"


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    notes = read_json(LIT / "reading_notes.json")
    metadata = read_json(LIT / "source_metadata.json")
    additions = read_json(HERE / "reading_additions.json")
    retrieval = {r["key"]: r for r in read_json(HERE / "retrieval_manifest.json")}
    sources = {r["key"]: r for r in metadata}
    for key, note in additions.items():
        pdf = next(a for a in retrieval[key]["attempts"] if a.get("sha256"))
        assert (ROOT / pdf["cache_path"]).read_bytes().startswith(b"%PDF")
        cf = CACHE / (key + ".crossref.json")
        primary = read_json(cf)["message"] if cf.exists() else None
        if primary:
            title = primary["title"][0]
            authors = " and ".join(
                a["family"] + ", " + a.get("given", "") for a in primary["author"]
            )
            venue = primary.get("container-title", ["UNKNOWN"])[0]
            doi = primary["DOI"]
            year = primary["published"]["date-parts"][0][0]
            meta_url = "https://api.crossref.org/works/" + doi
        else:
            html = (CACHE / (note["arxiv_metadata_key"] + ".source")).read_text(encoding="utf-8")

            def field(name):
                return re.findall('<meta name="' + name + '" content="([^"]*)"', html)

            title = field("citation_title")[0]
            authors = " and ".join(field("citation_author"))
            aid = field("citation_arxiv_id")[0]
            venue = "arXiv:" + aid
            doi = "10.48550/arXiv." + aid
            year = int(field("citation_date")[0][:4])
            meta_url = "https://arxiv.org/abs/" + aid
        sources[key] = {
            "key": key,
            "bibliography_key": note["bibliography_key"],
            "doi_or_url": "https://doi.org/" + doi,
            "doi": doi,
            "year": year,
            "venue": venue,
            "title": title,
            "authors": authors,
            "checked_date": "2026-11-16",
            "metadata_matched": "Y",
            "verification_method": (
                "Primary registration/record and manually matched full PDF title/authors"
            ),
            "metadata_source": meta_url,
            "source_url": pdf["url"],
            "source_sha256": pdf["sha256"],
            "source_hash_kind": "PDF bytes",
        }
        notes[key] = {
            k: v
            for k, v in note.items()
            if k
            not in ["bibliography_key", "arxiv_metadata_key", "evidence_quote", "evidence_page"]
        }
    for key, title, authors, url, cache_name, venue in [
        (
            "surge2026",
            "surge-fm-v3 model card",
            "{Tylerbry1}",
            "https://huggingface.co/Tylerbry1/surge-fm-v3/blob/92e3f180d8bad6864ce1d24ec4f05ac5d2f0f309/README.md",
            "surge_model_card.source",
            "Hugging Face model card; not peer reviewed",
        ),
        (
            "chang2026",
            (
                "Replication package for Battery charging demand statistics and the "
                "evaluation of U.S. day-ahead load forecasts"
            ),
            "Chang, Liang-Cheng",
            "https://doi.org/10.5281/zenodo.24049915",
            "battery_eia_record.source",
            "Zenodo data set and software, version 1.2",
        ),
    ]:
        sources[key] = {
            "key": key,
            "bibliography_key": key,
            "doi_or_url": url,
            "year": 2026,
            "venue": venue,
            "title": title,
            "authors": authors,
            "checked_date": "2026-11-16",
            "metadata_matched": "Y",
            "verification_method": (
                "Primary pinned model card or version-specific deposit record and README inspected"
            ),
            "metadata_source": url,
            "source_url": url,
            "source_sha256": hashlib.sha256((CACHE / cache_name).read_bytes()).hexdigest(),
            "source_hash_kind": "local primary-source snapshot; not a manuscript PDF",
            "reference_type": "misc",
        }
    notes["surge2026"] = {
        "full_text_read": "Y",
        "pages_read": "entire pinned model card (unpaginated); not a paper",
        "level": "BA",
        "n_clients": "53 BAs as self-reported",
        "country": "US",
        "weather_input": (
            "archived Open-Meteo prior-day forecasts; observed-weather and "
            "positional-lag correction notice"
        ),
        "operator_forecast_as_input": "UNKNOWN",
        "fl_method": "Chronos-2 fine-tuning; no FL protocol established by the card",
        "cold_start_or_new_client": "UNKNOWN: no donor-excluded history-grid protocol established",
        "notes": (
            "Direct gray-literature overlap with BA weather-timing and "
            "lag/duplicate audits. Do not claim the first BA audit. Performance "
            "and training/test chronology are not independently reproduced or "
            "endorsed."
        ),
        "review_role": "external artifact",
        "study_family": "surge2026",
        "include_decision": "external_artifact",
    }
    notes["chang2026"] = {
        "full_text_read": "N",
        "pages_read": (
            "entire deposit record and archive README; manuscript unavailable in inspected archive"
        ),
        "level": "BA",
        "n_clients": "49 BAs as described in record",
        "country": "US",
        "weather_input": (
            "Open-Meteo historical weather for assessment, not an NWP issue-time audit"
        ),
        "operator_forecast_as_input": "comparator audit",
        "fl_method": "UNKNOWN: manuscript not read",
        "notes": (
            "Direct artifact-level precedent for EIA-930 forecast comparability "
            "and operator-source/charging checks. Readme identifies source "
            "definitions as a benchmarking concern. Its manuscript claims and "
            "numeric results are not independently verified."
        ),
        "review_role": "external artifact",
        "study_family": "chang2026",
        "include_decision": "external_artifact",
    }
    # Preserve the unresolved seed; a blocked full text is never converted into an exclusion.
    for key, note in notes.items():
        if "120860" in str(sources.get(key, {}).get("doi_or_url", "")):
            note["include_decision"] = "access_blocked_required_seed"
            update = (
                "Rechecked 2026-11-16: publisher HTTP403; OpenAlex closed; Semantic "
                "Scholar returns no open PDF. Protocol details remain UNKNOWN."
            )
            if update not in note["notes"]:
                note["notes"] += " " + update
    with (LIT / "screening_log.csv").open(encoding="utf-8") as f:
        screen = list(csv.DictReader(f))
    for row in screen:
        row.setdefault("prior_decision", row["decision"])
        row["screening_level"] = "full text" if row["full_text_read"] == "Y" else "title"
        row["checked_date"] = (
            "2026-11-16"
            if row["prior_decision"] in ["candidate_pending_manual", "title_triage_not_prioritized"]
            else "2026-11-11"
        )
        if row["key"] in additions:
            row.update(
                decision="included",
                full_text_read="Y",
                retrieval_attempted="Y",
                screening_level="full text",
                checked_date="2026-11-16",
                reason=(
                    "Entire primary full text inspected; explicit page evidence in "
                    "closure reading additions"
                ),
            )
        elif row["decision"] in ["candidate_pending_manual", "title_triage_not_prioritized"]:
            row.update(
                decision="title_screened_context_not_selected",
                reason=(
                    "Manual title screening completed 2026-11-16 for a bounded targeted "
                    "comparison; not selected for full-text inclusion. "
                    "Eligibility/absent protocol features are not inferred. Not a "
                    "full-text exclusion."
                ),
            )
        elif row["decision"] == "pending_full_text":
            row.update(
                decision="access_blocked_required_seed",
                checked_date="2026-11-16",
                reason=(
                    "Required Tang seed: publisher denied access; OpenAlex and Semantic "
                    "Scholar offer no open full text. Retain UNKNOWN; no "
                    "absence/priority inference."
                ),
            )
    columns = list(screen[0])
    for row in screen:
        for field in row:
            if field not in columns:
                columns.append(field)
    with (LIT / "screening_log.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(screen)
    write_json(LIT / "source_metadata.json", list(sources.values()))
    write_json(LIT / "reading_notes.json", notes)
    write_json(
        HERE / "closure_status.json",
        {
            "date": "2026-11-16",
            "review_type": "bounded targeted evidence review, not an exhaustive systematic review",
            "existing_search_records": len(screen),
            "previous_manual_title_backlog": 281,
            "new_entire_papers_read": len(additions),
            "new_external_artifacts_examined": 2,
            "manual_title_backlog_remaining": sum(
                r["decision"] == "candidate_pending_manual" for r in screen
            ),
            "background_records_not_read_in_full": sum(
                r["decision"] == "title_screened_context_not_selected" for r in screen
            ),
            "unavailable_required_seed": "Tang et al., 10.1016/j.apenergy.2023.120860",
            "claim_resolution": (
                "No first BA audit, first operator cold-start, new decomposition, "
                "new optimizer or FL superiority claim. Extension and "
                "protocol-specific empirical findings only."
            ),
            "chronology": (
                "This literature extension follows completed H1/H2 scoring. Frozen "
                "settings, cohorts, predictions and hypotheses were not altered."
            ),
        },
    )
    print("Merged explicit source reading and title-screen evidence")


if __name__ == "__main__":
    main()
