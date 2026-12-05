"""Export inspected literature evidence; this script does not decide what was read."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def write_csv(path, rows, columns=None):
    columns = columns or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export():
    notes = json.loads((HERE / "reading_notes.json").read_text(encoding="utf-8"))
    metadata = json.loads((HERE / "source_metadata.json").read_text(encoding="utf-8"))
    sources = {row["key"]: row for row in metadata}
    rows = []
    for key, note in notes.items():
        if note.get("include_decision") == "exclude":
            continue
        source = sources[key]
        rows.append({**source, **note, "review_decision": note.get("include_decision", "included")})
    columns = [
        "key",
        "bibliography_key",
        "doi_or_url",
        "year",
        "venue",
        "title",
        "authors",
        "full_text_read",
        "pages_read",
        "level",
        "n_clients",
        "country",
        "data_public",
        "horizon",
        "weather_input",
        "operator_forecast_as_input",
        "fl_method",
        "cold_start_or_new_client",
        "per_client_harm_reported",
        "transfer_vs_federation_separated",
        "comm_bytes_reported",
        "benchmark_or_code_released",
        "notes",
        "review_role",
        "study_family",
        "review_decision",
    ]
    included = [row for row in rows if row["review_decision"] == "included"]
    assert len(included) >= 30 and all(row["full_text_read"] == "Y" for row in included)
    write_csv(HERE / "extraction.csv", rows, columns)
    verification = [
        {**row, "full_text_read": notes.get(row["key"], {}).get("full_text_read", "N")}
        for row in metadata
    ]
    assert all(row["metadata_matched"] == "Y" for row in verification)
    write_csv(
        HERE / "references_verification.csv",
        verification,
        [
            "bibliography_key",
            "key",
            "doi_or_url",
            "checked_date",
            "metadata_matched",
            "full_text_read",
            "verification_method",
            "metadata_source",
            "source_url",
            "source_sha256",
            "source_hash_kind",
            "title",
            "authors",
            "year",
            "venue",
        ],
    )
    bibliography = []
    for row in metadata:
        venue = row["venue"]
        conference = any(
            word in venue for word in ("Proceedings", "Conference", "Advances in Neural")
        )
        kind = row.get("reference_type") or (
            "misc" if row["key"] == "eia930" else "inproceedings" if conference else "article"
        )
        fields = {
            "author": row["authors"],
            "title": "{" + row["title"] + "}",
            "year": str(row["year"]),
            "booktitle" if conference else "journal": venue,
            "url": row["doi_or_url"],
        }
        for field in ("doi", "volume", "pages"):
            if row.get(field):
                fields[field] = (
                    str(row[field]).replace("-", "--") if field == "pages" else row[field]
                )
        if row["key"] == "eia930":
            fields["note"] = "Accessed 2026-11-11 UTC; no publication date asserted"

        def escape(value):
            return value.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")

        body = ",\n".join(f"  {key} = {{{escape(value)}}}" for key, value in fields.items())
        bibliography.append(f"@{kind}{{{row['bibliography_key']},\n{body}\n}}")
    (HERE.parent / "paper/references.bib").write_text(
        "\n\n".join(bibliography) + "\n", encoding="utf-8"
    )
    screen = list(csv.DictReader((HERE / "screening_log.csv").open(encoding="utf-8")))
    summary = {
        "query_log_rows": len(
            list(csv.DictReader((HERE / "query_log.csv").open(encoding="utf-8")))
        ),
        "screening_records_after_version_deduplication": len(screen),
        "screening_decisions": {
            status: sum(r["decision"] == status for r in screen)
            for status in sorted({r["decision"] for r in screen})
        },
        "included_full_text_reports": len(included),
        "included_study_families": len({row["study_family"] for row in included}),
        "energy_reports": sum(row["review_role"] != "methodological seed" for row in included),
        "methodological_seeds": sum(
            row["review_role"] == "methodological seed" for row in included
        ),
        "backward_pre2017_timing_exceptions": sum(
            row["review_role"] == "backward timing exception" for row in included
        ),
        "verified_bibliography_entries": len(metadata),
        "unverified_bibliography_entries": 0,
        "limitations": (
            "Bounded targeted review using OpenAlex fallback and explicit seeds. Title-screened "
            "context records are not full-text exclusions. Unavailable databases and an "
            "access-blocked "
            "required seed prevent an exhaustive systematic-review or priority claim."
        ),
    }
    (HERE / "screening_counts.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    export()
