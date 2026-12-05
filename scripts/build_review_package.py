"""Prepare portable author-review text without changing experiment outputs."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/review_20261116"
BASE = ROOT / "reports/completed_b_20261111_v3"

RELATED = """## Related work

The comparison is an extension of established system-load and transfer work.
[Fay and Ringwood](https://doi.org/10.1109/TPWRS.2009.2038704) examined weather
forecast uncertainty in system-load prediction. More recently,
[Kaljevic et al.](https://arxiv.org/abs/2610.07232) compared absent, perfectly
known and synthetically uncertain future covariates on ISO/utility datasets,
including an operator demand-forecast input. Their perturbation experiment
differs from our use of issued HRRR forecasts with archived availability
evidence; future-covariate sensitivity itself is not a new question.

Operator-scale transfer and cold start also have direct precedents.
[Tzortzis et al.](https://doi.org/10.3390/math12010019) exclude a target country
from source pretraining and fine-tune a transferred MLP.
[Pendyala et al.](https://arxiv.org/abs/2609.06656) examine short target contexts
for utility/zone forecasting with a foundation model. Their daily forecast
horizons differ from our hourly day-ahead task; a 30-day forecast horizon must
not be confused with a 30-day training-history budget. General operator-scale
donor exclusion, fine-tuning and limited-history forecasting are established.

[Hertel et al.](https://arxiv.org/abs/2607.15705) release a benchmark across TSO,
feeder and customer levels with covariate ablations and public model predictions;
they explicitly acknowledge weather that may be unavailable at the forecast
time. [BuildingsBench](https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf)
provides an earlier large-scale load-transfer benchmark. Benchmark release,
strong tree controls and per-series comparisons are not introduced here.

At household/building level,
[Widmer et al.](https://doi.org/10.1016/j.egyai.2023.100253),
[Briggs et al.](https://doi.org/10.1109/OAJPE.2022.3206220),
[Taik and Cherkaoui](https://doi.org/10.1109/ICC40277.2020.9148937),
[Barja-Martinez et al.](https://doi.org/10.1109/TIA.2024.3462668),
[Moon et al.](https://doi.org/10.3390/en13040886), and
[Ristovska et al.](https://doi.org/10.1016/j.egyai.2026.100815) establish transfer,
federation, personalization and unseen-client comparisons. General separation
of these effects is established; expressing them as ratios does not create a
new decomposition concept.

Relevant gray literature also constrains priority claims. The pinned
[surge-fm-v3 card](https://huggingface.co/Tylerbry1/surge-fm-v3/blob/92e3f180d8bad6864ce1d24ec4f05ac5d2f0f309/README.md)
discusses BA forecast-weather leakage, positional lags and duplicated rows.
[Chang's EIA-930 replication deposit](https://doi.org/10.5281/zenodo.24049915)
describes operator-comparator and demand-definition checks. We inspected these
primary artifacts, but did not independently reproduce their results or inspect
Chang's associated manuscript. No first-BA-audit claim is made.

The bounded review contains 38 inspected reports in 37 study families; 704
title-screened context records were not selected for full-text inclusion.
Tang et al. (10.1016/j.apenergy.2023.120860) remains access blocked and cannot
support an inference about missing competing features. The literature extension
was completed after holdout scoring and did not change models or hypotheses.
The supported contribution is the specific joint timing audit, archived forecast
evidence, controlled onboarding comparison and reproducible mixed findings.

"""


def portable_links(text):
    def link(match):
        label, raw = match.groups()
        path = Path(raw.replace("\\", "/"))
        try:
            rel = path.relative_to(ROOT)
        except ValueError:
            return match.group(0)
        name = rel.as_posix()
        replacements = {
            "outputs/leakage/tables/": "reports/validation_b/leakage/",
            "outputs/cold_start/val/": "reports/validation_b/cold_start/",
            "outputs/holdout/H1/leakage/tables/": "reports/holdout_b/H1/leakage/tables/",
            "outputs/holdout/H2/leakage/tables/": "reports/holdout_b/H2/leakage/tables/",
            "outputs/holdout/H1/cold_start/H1/": "reports/holdout_b/H1/cold_start/",
            "outputs/holdout/H2/cold_start/H2/": "reports/holdout_b/H2/cold_start/",
        }
        for old, new in replacements.items():
            if name.startswith(old) and (ROOT / name.replace(old, new, 1)).is_file():
                name = name.replace(old, new, 1)
                break
        if name.startswith("outputs/"):
            # Runtime paths are represented by the attached release candidate.
            return f"{label} (runtime evidence; see [artifact index](EVIDENCE_INDEX.md))"
        return f"[{label}](<{Path(os.path.relpath(ROOT / name, OUT)).as_posix()}>)"

    return re.sub(
        r"\[([^\]]+)\]\(<(C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/[^>]+)>\)", link, text
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manuscript = (BASE / "PAPER_B.md").read_text(encoding="utf-8")
    metadata = json.loads((ROOT / "paper/manuscript_metadata.json").read_text(encoding="utf-8"))
    _, remainder = manuscript.split("\n", 1)
    title = "# " + metadata["title"]
    byline = "\n\nSai Kalyani Rachapalli; Siddhartha Patnala; Manoj Pammina\n\n"
    byline += "Affiliations and corresponding author: UNKNOWN pending author confirmation.\n"
    manuscript = title + byline + remainder
    a = manuscript.index("## Related work")
    b = manuscript.index("## Data and forecast task", a)
    manuscript = manuscript[:a] + RELATED + manuscript[b:]
    manuscript = manuscript.replace("](figures/", "](../completed_b_20261111_v3/figures/")
    manuscript = manuscript.replace(
        "Public DOI, final author/affiliation metadata, contributions, funding/conflicts,\n"
        "target venue and maintenance contact are UNKNOWN pending author confirmation.",
        "The authors are Sai Kalyani Rachapalli (first and lead author), Siddhartha Patnala\n"
        "and Manoj Pammina. This research was self-funded. Affiliations, corresponding\n"
        "author, contributions, conflicts, final venue and maintenance contact remain\n"
        "UNKNOWN pending confirmation. A public benchmark DOI is not yet reserved.",
    )
    manuscript += (
        "\nAuthor contacts: rsaikalyani@ieee.org; sid.patnala@ieee.org; "
        "manoj.pammina.jobs@gmail.com.\n"
    )
    manuscript += (
        "\nAI tools assisted software development, research organization, source review "
        "and drafting. The authors must verify and approve the final work and "
        "publisher-specific disclosure.\n"
    )
    sources = json.loads((ROOT / "lit_review/source_metadata.json").read_text(encoding="utf-8"))
    cited = {x.lower().rstrip("/") for x in re.findall(r"\]\((https?://[^)]+)\)", manuscript)}
    references = []
    for m in sources:
        aliases = {m["doi_or_url"], m.get("source_url", "")}
        doi = m.get("doi", "").lower()
        if "10.48550/arxiv." in doi:
            aliases.add("https://arxiv.org/abs/" + doi.split("arxiv.", 1)[1])
        if m["key"] == "buildingsbench2023":
            aliases.add(
                "https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf"
            )
        if m["key"] == "W7212056036":
            aliases.add("https://arxiv.org/abs/2609.06656")
        if {x.lower().rstrip("/") for x in aliases} & cited:
            display_authors = m["authors"].replace(" and ", "; ").replace("{", "").replace("}", "")
            references.append(
                f"- {display_authors} ({m['year']}). {m['title']}. {m['venue']}. "
                f"[{m['doi_or_url']}]({m['doi_or_url']})"
            )
    manuscript += "\n## References\n\n" + "\n\n".join(references) + "\n"
    (OUT / "PAPER_B.md").write_text(manuscript, encoding="utf-8", newline="\n")
    # Numerical tables are copied, never refit or recomputed for the literature update.
    summary = portable_links((BASE / "SUMMARY.md").read_text(encoding="utf-8"))
    summary = summary.replace(
        "# SAFE GRID completed approved evaluation",
        "# Preserved approved evaluation and review addendum",
        1,
    )
    summary = summary.replace(
        "## val",
        "This is the original numerical evidence snapshot. Its historical "
        "literature/authorship/status sections describe 2026-11-11; the "
        "[current review index](README.md), [author record](../../paper/authors.yaml) "
        "and [literature extension](../../lit_review/closure_20261116/README.md) "
        "supersede those status statements. No result table was changed.\n\n## val",
        1,
    )
    (OUT / "RESULTS.md").write_text(summary, encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "manuscript": "reports/review_20261116/PAPER_B.md",
                "verified_references": len(references),
                "numeric_tables_source": BASE.as_posix(),
            }
        )
    )


if __name__ == "__main__":
    main()
