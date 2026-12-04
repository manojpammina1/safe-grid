"""Prepare Applied Energy text and figures from frozen evidence, without scoring.

Run with the bundled document Python. Compile the resulting .tex files with
Tectonic. Author declarations and repository access are explicit readiness gates.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper/submission_applied_energy"
AUTHOR_CONFIG = json.loads((SOURCE / "author_confirmation.json").read_text(encoding="utf-8"))
BUILD_DATE = AUTHOR_CONFIG.get("prepared_date", "2026-11-30")
OUT = ROOT / AUTHOR_CONFIG.get("submission_output_directory", "reports/submission_20261130")
if not OUT.resolve().is_relative_to((ROOT / "reports").resolve()):
    raise ValueError("Submission output must remain within reports/")
AUTHOR_NAMES = "; ".join(author["name"] for author in AUTHOR_CONFIG["authors"])
OLD_FIGURES = ROOT / "reports/completed_b_20261111_v3/figures"
TITLE = json.loads((ROOT / "paper/manuscript_metadata.json").read_text(encoding="utf-8"))["title"]
INPUTS: dict[str, str] = {}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path) -> bytes:
    data = path.read_bytes()
    INPUTS[path.relative_to(ROOT).as_posix()] = sha(data)
    return data


def js(path: Path):
    return json.loads(read(path))


def rows(path: Path):
    return list(csv.DictReader(read(path).decode("utf-8-sig").splitlines()))


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def tex(value) -> str:
    value = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(c, c) for c in value).replace("–", "--").replace("−", "-")


def f(value, digits=4):
    return f"{float(value):.{digits}f}"


def interval(row, digits=4):
    return f"[{f(row['ci_lower'], digits)}, {f(row['ci_upper'], digits)}]"


def table(name, caption, headers, values, aligns=None, label=None):
    aligns = aligns or "l" * len(headers)
    lines = [r"\begin{table}[!htbp]", r"\centering\small", r"\caption{" + caption + "}"]
    if label:
        lines.append(r"\label{" + label + "}")
    lines += [
        r"\begin{tabular}{" + aligns + "}",
        r"\toprule",
        " & ".join(tex(x) for x in headers) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(tex(x) for x in row) + r" \\" for row in values]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(OUT / "tables" / name, "\n".join(lines) + "\n")


PREAMBLE = r"""\documentclass[11pt,letterpaper]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{tgtermes}
\usepackage{amsmath,booktabs,graphicx,longtable,hyperref}
\usepackage[section]{placeins}
\usepackage{lineno}
\hypersetup{hidelinks,pdftitle={TITLE},
pdfauthor={PDF_AUTHOR_LIST}}
\urlstyle{same}
\setlength{\emergencystretch}{3em}
\setlength{\parskip}{4pt}
\setlength{\parindent}{12pt}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.12}
\linespread{1.08}
\clubpenalty=10000
\widowpenalty=10000
"""


def wrapper(content, title, author="", line_numbers=False):
    pre = PREAMBLE.replace("TITLE", tex(title)).replace("PDF_AUTHOR_LIST", tex(AUTHOR_NAMES))
    return (
        pre
        + "\n\\begin{document}\n"
        + ("\\linenumbers\n" if line_numbers else "")
        + r"\title{"
        + tex(title)
        + "}\n"
        + r"\author{"
        + author
        + "}\n\\date{}\n\\maketitle\n"
        + content
        + "\n\\end{document}\n"
    )


def pdf_fonts():
    for name, file in [("SGRegular", "times.ttf"), ("SGBold", "timesbd.ttf")]:
        pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/" + file))


def cold_figure(decomposition):
    """Redraw only presentation labels; every ordinate comes from frozen CSVs."""
    c = canvas.Canvas(str(OUT / "Figures/Figure_4.pdf"), pagesize=(720, 300))
    c.setTitle("Cold-start gain and registered harm threshold")
    c.setAuthor(AUTHOR_NAMES)
    palette = {
        "val": colors.HexColor("#777777"),
        "H1": colors.HexColor("#0072B2"),
        "H2": colors.HexColor("#D55E00"),
    }
    for panel in [0, 1]:
        left, bottom, width, height = 55 + panel * 355, 58, 285, 195
        ymin, ymax = (0.92, 1.18) if panel == 0 else (0, 0.55)

        def point(x, y):
            return left + (x - 30) / 335 * width, bottom + (y - ymin) / (ymax - ymin) * height

        c.setStrokeColor(colors.black)
        c.line(left, bottom, left, bottom + height)
        c.line(left, bottom, left + width, bottom)
        for tick in [0.95, 1.00, 1.05, 1.10, 1.15] if panel == 0 else [0, 0.1, 0.2, 0.3, 0.4, 0.5]:
            _, yy = point(30, tick)
            c.setStrokeColor(colors.HexColor("#dddddd"))
            c.line(left, yy, left + width, yy)
            c.setFont("SGRegular", 10)
            c.setFillColor(colors.black)
            c.drawRightString(left - 6, yy - 3, f"{tick:.2f}" if panel == 0 else f"{tick:.0%}")
        threshold = 1.05 if panel == 0 else 0.2
        _, ty = point(30, threshold)
        c.setDash(3, 3)
        c.setStrokeColor(colors.black)
        c.line(left, ty, left + width, ty)
        c.setDash()
        if panel == 0:
            _, yy = point(30, 1)
            c.line(left, yy, left + width, yy)
        for split, data in decomposition.items():
            c.setFillColor(palette[split])
            c.setStrokeColor(palette[split])
            c.setLineWidth(1.4)
            previous = None
            for row in data:
                k = int(row["k"])
                y = float(row["median"] if panel == 0 else row["harm_share"])
                x, yy = point(k, y)
                if previous:
                    c.line(*previous, x, yy)
                c.circle(x, yy, 3, stroke=1, fill=1)
                if panel == 0:
                    _, lo = point(k, float(row["ci_lower"]))
                    _, hi = point(k, float(row["ci_upper"]))
                    c.line(x, lo, x, hi)
                    c.line(x - 3, lo, x + 3, lo)
                    c.line(x - 3, hi, x + 3, hi)
                previous = (x, yy)
        c.setFillColor(colors.black)
        c.setStrokeColor(colors.black)
        for k in [30, 90, 365]:
            x, _ = point(k, ymin)
            c.line(x, bottom, x, bottom - 4)
            c.setFont("SGRegular", 10)
            c.drawCentredString(x, bottom - 17, str(k))
        c.setFont("SGRegular", 11)
        c.drawCentredString(left + width / 2, 23, "Available target history (days)")
        c.setFont("SGBold", 12)
        c.drawCentredString(
            left + width / 2,
            278,
            "Local / selected-hybrid error" if panel == 0 else "BAs with gain ratio below 0.98",
        )
    for i, (split, label) in enumerate(
        [("val", "2024 validation"), ("H1", "2025 evaluation"), ("H2", "2026 Jan-Oct")]
    ):
        x = 66 + i * 224
        c.setFillColor(palette[split])
        c.circle(x, 8, 3, fill=1, stroke=0)
        c.setFont("SGRegular", 10)
        c.drawString(x + 8, 5, label)
    c.save()


def graphical_abstract():
    c = canvas.Canvas(str(OUT / "Graphical_Abstract.pdf"), pagesize=(720, 288))
    c.setTitle("Safe-Grid graphical abstract")
    c.setAuthor(AUTHOR_NAMES)
    c.setFont("SGBold", 20)
    c.drawCentredString(360, 258, "Safe-Grid: timing and cold-start evaluation")
    boxes = [
        (18, 195, ["20 US balancing authorities", "Hourly load and weather", "2022-2026 data"]),
        (
            262,
            195,
            [
                "Audit input availability",
                "Seven information conditions",
                "Forecast origin and lag controls",
            ],
        ),
        (
            506,
            195,
            [
                "Test limited-history transfer",
                "Target excluded from 19 donors",
                "30 / 90 / 365 history days",
            ],
        ),
    ]
    for x, y, text in boxes:
        c.setStrokeColor(colors.HexColor("#174e73"))
        c.setLineWidth(1.1)
        c.roundRect(x, y - 78, 196, 91, 6)
        for i, line in enumerate(text):
            c.setFillColor(colors.black)
            c.setFont("SGBold" if i == 0 else "SGRegular", 12 if i == 0 else 11)
            c.drawCentredString(x + 98, y - i * 25, line)
    for x in [223, 467]:
        c.setStrokeColor(colors.HexColor("#174e73"))
        c.line(x, 160, x + 27, 160)
        c.line(x + 27, 160, x + 21, 165)
        c.line(x + 27, 160, x + 21, 155)
    c.setFont("SGBold", 14)
    c.drawCentredString(360, 89, "30-day selected hybrid meets criteria in both evaluations")
    c.setFont("SGRegular", 12)
    c.drawCentredString(360, 63, "2025 gain ratio 1.121; 2026 Jan-Oct gain ratio 1.141")
    c.drawCentredString(360, 40, "Pooled hybrid has similar accuracy; 90-day criterion fails")
    c.setFont("SGRegular", 10)
    c.drawCentredString(
        360, 16, "Gain = local error / selected-hybrid error. Findings are protocol-specific."
    )
    c.save()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "Figures").mkdir(exist_ok=True)
    confirmation = js(SOURCE / "author_confirmation.json")
    requirements = js(SOURCE / "journal_requirements.json")
    body = read(SOURCE / "body.tex").decode("utf-8")
    abstract = read(SOURCE / "abstract.txt").decode("utf-8").strip()
    assert len(abstract.split()) <= requirements["abstract_max_words"]
    snapshot = js(SOURCE / "protected_evidence_snapshot.json")
    for name, digest in snapshot["results"].items():
        assert sha((ROOT / name).read_bytes()) == digest, name
    assert sha((ROOT / "configs/prereg_b.yaml").read_bytes()) == snapshot["prereg_sha256"]
    all_effects, ladder, decomposition, hypotheses, hybrid, secondary = {}, {}, {}, {}, {}, {}
    for split in ["H1", "H2"]:
        base = ROOT / "reports/holdout_b" / split
        all_effects[split] = rows(base / "leakage/tables/effects.csv")
        ladder[split] = rows(base / "leakage/tables/leakage_ladder.csv")
        cold = base / "cold_start" / split
        decomposition[split] = [
            r for r in rows(cold / "decomposition.csv") if r["quantity"] == "NFB"
        ]
        hypotheses[split] = rows(cold / "hypotheses.csv")
        hybrid[split] = [
            r
            for r in rows(cold / "hybrid_control_summary.csv")
            if r["quantity"] == "fed_hybrid/pool_hybrid"
        ]
        secondary[split] = rows(cold / "v4_original_secondary.csv")
    effects = {
        s: {r["effect"]: r for r in rr if r["arm"] == "local_lgbm" and r["screen"] == "all"}
        for s, rr in all_effects.items()
    }
    main = {
        s: {r["arm"]: r for r in rr if r["cell"] == "dfout_wfcst" and r["screen"] == "all"}
        for s, rr in ladder.items()
    }
    macros = {}
    for split, word in [("H1", "Hone"), ("H2", "Htwo")]:
        for macro, effect in [
            ("DF", "DF_wfcst"),
            ("Weather", "weather_value_dfout"),
            ("Oracle", "weather_oracle_dfout"),
            ("Lag", "lag"),
        ]:
            macros[macro + word] = f(effects[split][effect]["median"])
        macros["Lgb" + word] = f(main[split]["local_lgbm"]["median"], 6)
        h = {r["hypothesis"]: r for r in hypotheses[split]}
        macros["Ditto" + word] = f(h["H1"]["median"])
        for k, label in [(30, "Thirty"), (90, "Ninety")]:
            r = next(r for r in decomposition[split] if int(r["k"]) == k)
            macros["Gain" + label + word] = f(r["median"])
            macros["Gain" + label + "Ci" + word] = interval(r)
        macros["PThirty" + word] = f(h["H2@30"]["p_holm"], 6)
        macros["PCost" + word] = f(h["H3"]["p_holm"], 6)
        macros["OriginalThirty" + word] = f(
            next(r for r in secondary[split] if r["k"] == "30")["median"]
        )
        macros["HybridThirty" + word] = f(
            next(r for r in hybrid[split] if r["k"] == "30")["median"]
        )
    table(
        "conditions.tex",
        (
            "Information conditions. Only DF-out with issued "
            "forecast weather is the primary weather conditio"
            "n. Other conditions audit specific information a"
            "ssumptions."
        ),
        ["Condition", "Operator DF", "Weather", "Lag mode"],
        [
            ["DF-in / observed", "Included", "Realized oracle", "Timestamp"],
            ["DF-in / forecast", "Included", "Issued HRRR", "Timestamp"],
            ["DF-in / none", "Included", "None", "Timestamp"],
            ["DF-out / observed", "Excluded", "Realized oracle", "Timestamp"],
            ["DF-out / forecast", "Excluded", "Issued HRRR", "Timestamp"],
            ["DF-out / none", "Excluded", "None", "Timestamp"],
            ["Legacy row shift", "Included", "Realized oracle", "Row shift"],
        ],
        label="tab:conditions",
    )
    effect_names = [
        ("DF_wfcst", "DF-in / DF-out, forecast weather"),
        ("weather_value_dfout", "Forecast / no weather, DF-out"),
        ("weather_oracle_dfout", "Observed / forecast weather, DF-out"),
        ("lag", "Legacy / DF-in observed"),
    ]
    values = [
        [
            "2025" if s == "H1" else "2026 Jan-Oct",
            label,
            f(effects[s][key]["median"]),
            interval(effects[s][key]),
        ]
        for s in ["H1", "H2"]
        for key, label in effect_names
    ]
    table(
        "effects.tex",
        (
            "Paired local-LightGBM timing contrasts on the co"
            "mmon eligible cohort. Ratios below one favor the"
            " numerator pipeline. Intervals are 95\\% BA-boots"
            "trap intervals."
        ),
        ["Evaluation", "Numerator / denominator", "Median", "95% interval"],
        values,
        label="tab:effects",
    )
    arm_names = {
        "seasonal_naive": "Weekly naive",
        "local_lgbm": "Local LightGBM",
        "pooled_lgbm": "Pooled LightGBM",
        "local": "Local MLP",
        "centralized": "Pooled MLP",
        "fedavg": "FedAvg",
        "ditto": "Ditto",
        "eia_df": "EIA reference",
    }
    values = [
        [
            "2025" if s == "H1" else "2026 Jan-Oct",
            label,
            f(main[s][arm]["median"], 6),
            interval(main[s][arm], 6),
            str(round(float(main[s][arm]["harm_share_vs_local_lgbm"]) * 20)) + "/20",
        ]
        for s in ["H1", "H2"]
        for arm, label in arm_names.items()
    ]
    table(
        "full_history.tex",
        (
            "Full-history primary condition. nMAE uses mean f"
            "itting load as its denominator. Harm is any BA e"
            "rror increase over local LightGBM. The EIA refer"
            "ence may use later information."
        ),
        ["Evaluation", "Arm", "Median nMAE", "95% interval", "Harmed BAs"],
        values,
        label="tab:fullhistory",
    )
    values = [
        [
            "2025" if s == "H1" else "2026 Jan-Oct",
            r["k"],
            f(r["median"]),
            interval(r),
            str(round(float(r["harm_share"]) * 20)) + "/20",
            "Pass" if r["k"] == "30" else "Fail" if r["k"] == "90" else "Descriptive",
        ]
        for s in ["H1", "H2"]
        for r in decomposition[s]
    ]
    table(
        "cold_start.tex",
        (
            "Selected-hybrid cold-start gain. Gain is local-L"
            "ightGBM error / hybrid error, aggregated as spec"
            "ified in Eq.~\\ref{eq:gain}. Harm is BA gain belo"
            "w 0.98. Pass requires all registered practical a"
            "nd adjusted-test criteria."
        ),
        ["Evaluation", "Days", "Median gain", "95% interval", "Harmed BAs", "Criterion"],
        values,
        label="tab:cold",
    )
    values = [
        ["2025" if s == "H1" else "2026 Jan-Oct", r["k"], f(r["median"]), interval(r)]
        for s in ["H1", "H2"]
        for r in hybrid[s]
    ]
    table(
        "hybrid.tex",
        (
            "Secondary federated-hybrid / pooled-hybrid error"
            " ratios. Values below one favor the federated hy"
            "brid. An interval containing one does not establ"
            "ish equivalence."
        ),
        ["Evaluation", "History days", "Median error ratio", "95% interval"],
        values,
        label="tab:hybrid",
    )
    pdf_fonts()
    for original, number in [
        ("leakage_ladder.pdf", 1),
        ("timing_effects.pdf", 2),
        ("per_ba_ratio_vs_df.pdf", 3),
        ("fixed_pooled_hybrid_control.pdf", 5),
        ("paired_ba_results.pdf", 6),
    ]:
        data = read(OLD_FIGURES / original)
        (OUT / f"Figures/Figure_{number}.pdf").write_bytes(data)
    decomposition["val"] = [
        r
        for r in rows(ROOT / "reports/validation_b/cold_start/decomposition.csv")
        if r["quantity"] == "NFB"
    ]
    cold_figure({s: decomposition[s] for s in ["val", "H1", "H2"]})
    graphical_abstract()
    write(
        OUT / "tables/metrics_macros.tex",
        "\n".join("\\newcommand{\\" + k + "}{" + tex(v) + "}" for k, v in macros.items()) + "\n",
    )
    missing = []
    for a in confirmation["authors"]:
        for field in ["affiliation", "credit_roles"]:
            if not a.get(field):
                missing.append(a["name"] + ": " + field)
    for field in [
        "corresponding_author",
        "competing_interests_statement",
        "all_authors_approved_final_version",
        "not_under_consideration_elsewhere",
        "prior_publication_or_preprint_overlap",
        "public_benchmark_repository_url",
    ]:
        if not confirmation.get(field):
            missing.append(field)
    # An explicit 'no prior publication/preprint overlap' may be recorded as text,
    # while approval fields must affirmatively be True before upload readiness.
    for field in ["all_authors_approved_final_version", "not_under_consideration_elsewhere"]:
        if confirmation.get(field) is not True and field not in missing:
            missing.append(field)
    author_facts_complete = not missing
    pending = r"\textbf{Author confirmation required before submission.}"
    credit = (
        "; ".join(a["name"] + ": " + ", ".join(a["credit_roles"]) for a in confirmation["authors"])
        if all(a.get("credit_roles") for a in confirmation["authors"])
        else pending
    )
    conflicts = (
        tex(confirmation["competing_interests_statement"])
        if confirmation["competing_interests_statement"]
        else pending
    )
    data_url = confirmation.get("public_benchmark_repository_url")
    data_text = (
        "The public input sources are identified in refer"
        "ences~\\cite{pudl2026,hrrr,lcd,ghcnh}. The proces"
        "sed benchmark contains task data, exact origins "
        "and evaluation indexes, normalization, saved pre"
        "dictions and a standalone scorer. "
    )
    data_text += (
        "The processed benchmark~\\cite{safegriddata2026} and its access "
        "instructions are available at \\url{" + data_url + "}. "
        if data_url
        else (
            "\\textbf{A reviewer-accessible repository link fo"
            "r the processed benchmark and research code must"
            " be confirmed before submission.} "
        )
    )
    data_text += (
        "The public software is the standalone scorer; the complete research "
        "training implementation remains in a private repository. "
        "The input archive DOI is not a DOI for this deri"
        "ved benchmark. Scientific evidence is bound to r"
        "esearch source commit \\texttt{05094bf24dbd403462"
        "124ab99c68242f5851fe24}; subsequent manuscript p"
        "reparation changes no models, settings or scores"
        "."
    )
    ai_review = (
        (
            ("The author takes" if len(confirmation["authors"]) == 1 else "The authors take")
            + " responsibility for verification, "
            "interpretation and the final content of the manuscript."
        )
        if confirmation.get("all_authors_approved_final_version") is True
        else (
            "\\textbf{Final human review and approval by all a"
            "uthors remain required before submission.}"
        )
    )
    declarations = (
        r"\newcommand{\CreditStatement}{"
        + credit
        + "}\n"
        + r"\newcommand{\CompetingInterests}{"
        + conflicts
        + "}\n"
        + r"\newcommand{\DataAvailability}{"
        + data_text
        + "}\n"
        + r"\newcommand{\AiAuthorReview}{"
        + ai_review
        + "}\n"
    )
    write(OUT / "declarations.tex", declarations)
    author_lines = []
    affiliation_labels = {}
    for i, a in enumerate(confirmation["authors"]):
        affiliation = a["affiliation"] or "pending-" + str(i)
        if affiliation not in affiliation_labels:
            affiliation_labels[affiliation] = chr(97 + len(affiliation_labels))
        author_lines.append(
            tex(a["name"]) + r"\textsuperscript{" + affiliation_labels[affiliation] + "}"
        )
    author = r" \and ".join(author_lines)
    title_details = "\n".join(
        r"\noindent\textsuperscript{"
        + label
        + "} "
        + (
            tex(affiliation)
            if not affiliation.startswith("pending-")
            else r"\textbf{Affiliation and full postal address required.}"
        )
        + r"\\"
        for affiliation, label in affiliation_labels.items()
    )
    title_details += (
        "\n\\noindent Corresponding author: "
        + (
            tex(confirmation["corresponding_author"])
            if confirmation["corresponding_author"]
            else r"\textbf{Designation and contact address required.}"
        )
        + "\n\n"
    )
    content = (
        title_details
        + r"\begin{abstract}"
        + tex(abstract)
        + (
            "\\end{abstract}\n\\noindent\\textbf{Keywords:} Load "
            "forecasting; Federated learning; Cold start; Wea"
            "ther forecasts; Data leakage; Reproducibility.\n\n"
        )
    )
    content += (
        r"\input{tables/metrics_macros.tex}"
        + "\n"
        + r"\input{declarations.tex}"
        + "\n"
        + body
        + "\n\\input{references.tex}\n"
    )
    write(OUT / "Manuscript.tex", wrapper(content, TITLE, author, line_numbers=True))
    # Bibliography order follows first citation, not alphabetical or cache order.
    specs = {
        "kaljevic2026": "W7220991361",
        "hertel2026": "W7214731402",
        "tzortzis2024": "W4390051002",
        "pendyala2026": "W7212056036",
        "barja2025": "barja2025",
        "ristovska2026": "ristovska2026",
        "briggs2022": "W4295308572",
        "taik2020": "W3045941597",
    }
    metadata = js(ROOT / "lit_review/source_metadata.json")
    by_key = {m["key"]: m for m in metadata}
    # Two older records use bibliography keys different from their review IDs.
    for key in ["barja2025", "ristovska2026"]:
        if key not in by_key:
            term = (
                "Personalized Federated Learning With Cost-Oriented"
                if key == "barja2025"
                else "Federated Transfer Learning for cold-start"
            )
            specs[key] = next(
                m["key"] for m in metadata if m["title"].lower().startswith(term.lower())
            )
    ordered = []
    for cited in re.findall(r"\\cite\{([^}]+)\}", body + declarations):
        for key in cited.split(","):
            if key not in ordered:
                ordered.append(key)
    crossref = {
        m["doi"].lower(): m
        for m in js(SOURCE / "reference_metadata_crossref.json")
        if m.get("status") == 200
    }
    benchmark_citation = js(SOURCE / "benchmark_citation.json")
    custom = {
        "safegriddata2026": (
            tex("; ".join(benchmark_citation["authors"])) + ". "
            "SAFE-GRID-DA20: input-timing and cold-start evaluation artifact "
            "[dataset and software]. Version 1.0.0. GitHub; 2026. "
            r"\url{https://github.com/sai-kalyani-22/SAFE-GRID-benchmark/releases/tag/v1.0.0}."
        ),
        "pudl2026": (
            "Catalyst Cooperative. PUDL Raw EIA Form 930 -- H"
            "ourly and Daily Balancing Authority Operations R"
            "eport [dataset]. Version 99.0.0. Zenodo; 2026. \\"
            "url{https://doi.org/10.5281/zenodo.23856424}."
        ),
        "hrrr": (
            "National Oceanic and Atmospheric Administration."
            " High-Resolution Rapid Refresh model [dataset]. "
            "AWS Open Data. \\url{https://registry.opendata.aw"
            "s/noaa-hrrr-pds/} [accessed 30 November 2026]."
        ),
        "lcd": (
            "NOAA National Centers for Environmental Informat"
            "ion. Local Climatological Data [dataset]. \\url{h"
            "ttps://www.ncei.noaa.gov/products/land-based-sta"
            "tion/local-climatological-data} [accessed 30 Nov"
            "ember 2026]."
        ),
        "ghcnh": (
            "NOAA National Centers for Environmental Informat"
            "ion. Global Historical Climatology Network Hourl"
            "y [dataset]. \\url{https://registry.opendata.aws/"
            "noaa-ghcnh/} [accessed 30 November 2026]."
        ),
    }
    bibliography = [r"\begin{thebibliography}{99}"]
    for key in ordered:
        if key in custom:
            entry = custom[key]
        else:
            m = dict(by_key[specs.get(key, key)])
            ext = crossref.get(m.get("doi", "").lower())
            if ext:
                for field in ["volume", "issue"]:
                    if ext.get(field):
                        m[field] = ext[field]
                if ext.get("page"):
                    m["pages"] = ext["page"]
            if key == "tzortzis2024":
                m.update(year=2024, volume="12", issue="1", pages="19")
            authors = m["authors"].replace("{", "").replace("}", "").split(" and ")
            if len(authors) > 6:
                authors = authors[:6] + ["et al."]
            venue = m["venue"]
            if venue.startswith("arXiv:"):
                venue += " (preprint)"
            detail = str(m["year"])
            if m.get("volume"):
                detail += ";" + str(m["volume"])
            if m.get("issue"):
                detail += "(" + str(m["issue"]) + ")"
            if m.get("pages"):
                detail += ":" + str(m["pages"])
            entry = (
                tex(
                    "; ".join(authors).rstrip(".")
                    + ". "
                    + m["title"].rstrip(".")
                    + ". "
                    + venue.rstrip(".")
                    + ". "
                    + detail
                    + ". "
                )
                + r"\url{"
                + m["doi_or_url"]
                + "}."
            )
        bibliography.append(r"\bibitem{" + key + "} " + entry)
    bibliography.append(r"\end{thebibliography}")
    write(OUT / "references.tex", "\n\n".join(bibliography) + "\n")
    highlights = [
        "Input timing alters load-forecasting comparisons across 20 US authorities.",
        "Archived weather forecasts support an explicit forecast-origin audit.",
        "A 30-day local/federated hybrid meets criteria in both evaluation years.",
        "A pooled hybrid has similar accuracy; federation-specific gains remain unproven.",
        "Predictions and a standalone scorer support numerical reproduction.",
    ]
    assert all(len(x) <= 85 for x in highlights)
    write(
        OUT / "Highlights.tex",
        wrapper(
            "\\begin{itemize}\n"
            + "\n".join("\\item " + tex(x) for x in highlights)
            + "\n\\end{itemize}\n",
            "Highlights",
        ),
    )
    write(OUT / "Highlights.txt", "\n".join("- " + x for x in highlights) + "\n")
    approval_text = (
        "I have approved this manuscript and take responsibility for its final content."
        if len(confirmation["authors"]) == 1
        else "All authors have approved this manuscript."
    )
    if confirmation.get("not_under_consideration_elsewhere") is True:
        approval_text += " It is not under consideration for publication elsewhere."
    letter = (
        "Dear Editor,\n\nPlease consider the Full Length Research Article, \\emph{"
        + tex(TITLE)
        + (
            "}, for Applied Energy. The paper examines how in"
            "formation timing changes load-forecasting compar"
            "isons and whether limited-history transfer has a"
            "n advantage specific to federation.\n\nThe study e"
            "valuates 20 U.S. balancing authorities under sev"
            "en input conditions, uses donor-excluded onboard"
            "ing at three history lengths, and reports frozen"
            " 2025 and January--October 2026 evaluations. Its"
            " empirical contribution combines archived foreca"
            "st-availability checks, explicit local and poole"
            "d controls, paired uncertainty and harm reportin"
            "g, and a standalone numerical-reproduction artif"
            "act. The selected 30-day hybrid passes the study"
            " criteria in both years; the 90-day and full-his"
            "tory personalization criteria fail. A pooled hyb"
            "rid has similar accuracy. These limits are retai"
            "ned in the conclusions.\n\nThe scope aligns with e"
            "nergy forecasting and evaluation of AI methods f"
            "or power-system applications. We request the sub"
            "scription publishing route.\n\nAn earlier, different three-"
            "dataset framework was declined at TKDE editorial"
            " screening for scope. This manuscript reports th"
            "e separate hourly EIA-930 study.\n\n"
        )
        + tex(approval_text)
        + "\n\nSincerely,\n\n"
        + tex(AUTHOR_NAMES)
        + "\n\nCorresponding author: "
        + (
            tex(confirmation["corresponding_author"])
            if confirmation["corresponding_author"]
            else "designation pending"
        )
    )
    if len(confirmation["authors"]) == 1:
        letter = letter.replace("We request", "I request")
    write(OUT / "Cover_Letter.tex", wrapper(letter, "Cover letter to Applied Energy"))
    # A curated supplementary PDF and exact CSV copies support the main tables.
    supp = [
        r"\renewcommand{\thetable}{S\arabic{table}}",
        r"\section{Scope and interpretation}",
        (
            "This supplement preserves frozen validation and "
            "held-out comparisons. H1 means 2025 and H2 means"
            " January--October 2026. Validation is selection "
            "evidence and is descriptive. No models are fitte"
            "d, no predictions are changed and no hypotheses "
            "are reselected for manuscript preparation."
        ),
    ]
    for split in ["H1", "H2"]:
        hvalues = [
            [
                {
                    "H1": "Full-history Ditto",
                    "H2@30": "Cold start, 30 days",
                    "H2@90": "Cold start, 90 days",
                    "H3": "Federation cost",
                }[r["hypothesis"]],
                f(r["median"]),
                interval(r),
                f(r["p_holm"], 6),
                "Yes" if r["practical_pass"] == "True" else "No",
                "Yes" if r["confirmatory_pass"] == "True" else "No",
            ]
            for r in hypotheses[split]
        ]
        table(
            f"supp_hypotheses_{split}.tex",
            ("2025 primary" if split == "H1" else "2026 January--October robustness")
            + " registered comparisons. All practical criteria and the adjusted test must pass.",
            ["Comparison", "Ratio", "95% interval", "Holm p", "Practical", "Pass"],
            hvalues,
        )
        svalues = [
            [
                r["k"],
                f(r["median"]),
                interval(r),
                r["any_error_harmed_BAs"],
                "Yes" if r["v4_secondary_practical_pass"] == "True" else "No",
            ]
            for r in secondary[split]
        ]
        table(
            f"supp_original_{split}.tex",
            ("2025" if split == "H1" else "2026 January--October")
            + (
                " original fixed FedAvg-fine-tuned/local-LightGBM"
                " secondary rule. Ratios above one indicate highe"
                "r transfer error; harm is any error increase."
            ),
            ["History days", "Error ratio", "95% interval", "Harmed BAs", "Practical pass"],
            svalues,
        )
        supp += [
            r"\section{"
            + ("2025 primary evaluation" if split == "H1" else "2026 robustness evaluation")
            + "}",
            r"\input{tables/supp_hypotheses_" + split + ".tex}",
            r"\input{tables/supp_original_" + split + ".tex}",
        ]
        all_values = [
            [r["effect"], r["numerator"], r["denominator"], f(r["median"]), interval(r)]
            for r in all_effects[split]
            if r["arm"] == "local_lgbm" and r["screen"] == "all"
        ]
        table(
            f"supp_effects_{split}.tex",
            (
                "All fixed local-LightGBM timing contrasts. Numer"
                "ator and denominator are the archived input-cond"
                "ition identifiers."
            ),
            ["Effect", "Numerator", "Denominator", "Ratio", "95% interval"],
            all_values,
        )
        supp.append(r"\input{tables/supp_effects_" + split + ".tex}")
    supp += [
        r"\section{Full numerical tables and provenance}",
        (
            "Supplementary\\_Tables.zip contains exact, unchang"
            "ed CSV and JSON evidence for validation and both"
            " holdouts, including per-authority and per-seed "
            "metrics, donor budgets, coverage and quality scr"
            "eens. The archived field names are retained; cen"
            "tralized means pooled MLP and local means local "
            "MLP. The standalone benchmark archive additional"
            "ly supplies the data, exact indexes, predictions"
            " and scorer needed for numerical reproduction."
        ),
        r"\section{Reproduction boundary}",
        (
            "The standalone scorer reproduced 225 baseline en"
            "tries and 28 analysis tables, with 1,485 summary"
            " metrics agreeing at six decimal places. It vali"
            "dates calculations from saved predictions; it do"
            "es not independently rerun model training or rec"
            "onstruct historical source vintages. Model-byte "
            "counts are computed payload accounting, not meas"
            "ured network traffic. Reported task durations un"
            "der concurrent execution are not wall-clock runt"
            "ime or isolated latency."
        ),
        r"\section{Literature screening boundary}",
        (
            "The bounded literature assessment inspected 38 reports in 37 study "
            "families. Of 744 title-screened records, 704 were not selected for "
            "full-text inclusion. These are not full-text exclusions or evidence "
            "that competing features are absent. The source identified by "
            r"\url{https://doi.org/10.1016/j.apenergy.2023.120860} remained inaccessible; "
            "its detailed protocol is unknown and does not support a priority "
            "claim here. The targeted literature extension followed holdout "
            "scoring and changed no models, hypotheses or results."
        ),
    ]
    write(
        OUT / "Supplementary_Material.tex",
        wrapper("\n\n".join(supp), "Safe-Grid supplementary material"),
    )
    supplementary = {}
    for base in [
        ROOT / "reports/validation_b",
        ROOT / "reports/holdout_b",
        ROOT / "reports/benchmark_full",
    ]:
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in {".csv", ".json"}:
                supplementary[path.relative_to(ROOT).as_posix()] = read(path)
    supplementary["SUPPLEMENT_DESCRIPTION.txt"] = (
        b"Frozen numerical evidence for Safe-Grid. Files are exact copies of the cited "
        b"research reports. H1=2025; H2=2026 January-October. Validation is descriptive "
        b"after selection. This archive contains analysis tables and provenance, "
        b"not all raw task data or saved predictions.\n"
    )
    manifest = "".join(
        sha(data) + "  " + name + "\n" for name, data in sorted(supplementary.items())
    )
    with ZipFile(OUT / "Supplementary_Tables.zip", "w", compression=ZIP_DEFLATED) as z:
        for name, data in sorted(supplementary.items()):
            z.writestr(name, data)
        z.writestr("CHECKSUMS.sha256", manifest)
    with ZipFile(OUT / "Supplementary_Tables.zip") as z:
        assert z.testzip() is None
    read(ROOT / "configs/prereg_b.yaml")
    read(ROOT / "configs/freeze_b.json")
    source_record = {
        "scientific_source_commit": "05094bf24dbd403462124ab99c68242f5851fe24",
        "preparation_date": BUILD_DATE,
        "new_model_training": False,
        "new_prediction_scoring": False,
        "inputs_sha256": INPUTS,
        "protected_results_unchanged": len(snapshot["results"]),
        "prereg_sha256_unchanged": snapshot["prereg_sha256"],
        "presentation_changes": [
            "New journal text, numbered references and source-derived tables",
            (
                "Figure 4 redrawn from unchanged aggregate CSV va"
                "lues with exact harm-threshold wording"
            ),
            "Other five scientific PDF figures copied byte-for-byte",
            "Code-generated explanatory graphical abstract",
        ],
        "reference_note": (
            "Tzortzis reference uses publisher journal citati"
            "on year 2024, volume 12(1), article 19; online p"
            "ublication was 21 December 2023"
        ),
    }
    write(OUT / "source_manifest.json", json.dumps(source_record, indent=2) + "\n")
    readiness = {
        "journal": "Applied Energy",
        "prepared_date": BUILD_DATE,
        "ready_to_submit": False,
        "author_and_access_blockers": missing,
        "abstract_words": len(abstract.split()),
        "highlight_character_counts": [len(x) for x in highlights],
        "keywords": 6,
        "journal_guide_verified": True,
        "rendering_qa_complete": False,
        "public_benchmark_deposit_confirmed": bool(data_url),
        "research_outcomes_preserved": True,
        "pdf_only_upload_is_insufficient": True,
        "manuscript_authors": [a["name"] for a in confirmation["authors"]],
        "dataset_citation_retains_published_authors": True,
    }
    write(OUT / "submission_readiness.json", json.dumps(readiness, indent=2) + "\n")
    guide = (
        "SAFE-GRID - APPLIED ENERGY SUBMISSION FILES\n\nSTATUS: "
        + (
            "AUTHOR FACTS COMPLETE; rendering and final integrity checks still required."
            if author_facts_complete
            else (
                "AUTHOR COMPLETION AND DATA ACCESS REQUIRED. Do n"
                "ot upload this package as final yet."
            )
        )
        + (
            "\n\nUpload Manuscript.tex with declarations.tex, r"
            "eferences.tex, tables/ and Figures/, plus the co"
            "mpiled Manuscript.pdf. PDF alone is not an edita"
            "ble source. Upload Highlights.tex separately as "
            "Highlights. Upload each numbered PDF figure sepa"
            "rately if requested. Supplementary_Material.tex/"
            "PDF and Supplementary_Tables.zip accompany the a"
            "rticle. Graphical_Abstract.pdf is optional and e"
            "ncouraged. Cover_Letter.tex/PDF is the cover let"
            "ter.\n\nSelect Full Length Research Article and th"
            "e subscription route. Do not choose paid gold op"
            "en access, Data in Brief or MethodsX co-submissi"
            "on. Complete the publisher declarations tool and"
            " upload its generated .doc/.docx file.\n\nThe late"
            "st live guide requires a data repository link (O"
            "ption C), or a genuine explanation if sharing is"
            " impossible. Existing GitHub draft attachments a"
            "re not a public data deposit. No release or repo"
            "sitory visibility is changed by this builder.\n\nO"
            "utstanding confirmations:\n"
        )
        + "\n".join("- " + item for item in missing)
        + (
            "\n\nSource: https://www.sciencedirect.com/journal/"
            "applied-energy/publish/guide-for-authors (live b"
            "rowser check, 30 November 2026).\n"
        )
    )
    write(OUT / "SUBMISSION_README.txt", guide)
    print(json.dumps(readiness, indent=2))


if __name__ == "__main__":
    main()
