"""Render and package the frozen-evidence article after manual visual review.

This performs document integrity checks only. It never fits or scores models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
CONFIRMATION = json.loads(
    (ROOT / "paper/submission_applied_energy/author_confirmation.json").read_text(encoding="utf-8")
)
OUT = ROOT / CONFIRMATION.get("submission_output_directory", "reports/submission_20261130")
if not OUT.resolve().is_relative_to((ROOT / "reports").resolve()):
    raise ValueError("Submission output must remain within reports/")
QA = ROOT / "outputs" / (OUT.name + "_work") / "qa"
DEPS = Path(
    "C:/Program Files/WindowsApps/"
    "OpenAI.CodexPrimaryRuntime.v26-1204-27-0_26.1204.27.0_x64__3k8sg7r9htsxt/dependencies"
)
PDFS = [
    "Manuscript",
    "Highlights",
    "Cover_Letter",
    "Supplementary_Material",
    "Graphical_Abstract",
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


def render():
    executable = DEPS / "native/poppler/Library/bin/pdftoppm.exe"

    def one(stem):
        pdf_digest = digest(OUT / (stem + ".pdf"))
        target = QA / stem / pdf_digest[:12]
        target.mkdir(parents=True, exist_ok=True)
        job = subprocess.run(
            [
                str(executable),
                "-r",
                "130",
                "-png",
                str(OUT / (stem + ".pdf")),
                str(target / "page"),
            ],
            capture_output=True,
            check=False,
        )
        (target / "render.log").write_bytes(job.stderr)
        if job.returncode:
            raise RuntimeError(f"Rendering failed for {stem}")
        return {
            "document": stem,
            "pages": len(PdfReader(OUT / (stem + ".pdf")).pages),
            "pdf_sha256": pdf_digest,
            "render_directory": target.relative_to(ROOT).as_posix(),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        record = list(pool.map(one, PDFS))
    subprocess.run(
        [
            str(executable),
            "-singlefile",
            "-scale-to-x",
            "1920",
            "-scale-to-y",
            "-1",
            "-png",
            str(OUT / "Graphical_Abstract.pdf"),
            str(OUT / "Graphical_Abstract"),
        ],
        check=True,
        capture_output=True,
    )
    save(QA / "rendered_documents.json", record)
    print(json.dumps(record, indent=2))


def verify_zip(path, entries):
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(name, data)
        archive.writestr(
            "CHECKSUMS.sha256",
            "".join(
                hashlib.sha256(data).hexdigest() + "  " + name + "\n"
                for name, data in sorted(entries.items())
            ),
        )
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        for name, data in entries.items():
            assert archive.read(name) == data


def finalize():
    readiness = json.loads((OUT / "submission_readiness.json").read_text())
    blockers = readiness["author_and_access_blockers"]
    if set(blockers) - {"not_under_consideration_elsewhere"}:
        raise RuntimeError("Author or data-access fields remain incomplete")
    deposit = json.loads((OUT / "public_benchmark_release.json").read_text())
    if not (
        deposit["public_release"]
        and deposit["unauthenticated_access_verified"]
        and deposit["public_asset_downloads_verified"]
        and deposit["source_repository_still_private"]
    ):
        raise RuntimeError("Public data deposit is not verified")
    expected_url = "https://github.com/sai-kalyani-22/SAFE-GRID-benchmark/releases/tag/v1.0.0"
    assert deposit["release_url"] == expected_url
    assert len(deposit["assets"]) == 2
    assert any(
        a["size"] == 887819059 and a["digest"] == "sha256:" + deposit["sha256"]
        for a in deposit["assets"]
    )
    rendered = json.loads((QA / "rendered_documents.json").read_text())
    for record in rendered:
        assert digest(OUT / (record["document"] + ".pdf")) == record["pdf_sha256"]
        assert len(list((ROOT / record["render_directory"]).glob("page-*.png"))) == record["pages"]
    texts = {}
    for stem in PDFS:
        text = "\n".join(
            page.extract_text() or "" for page in PdfReader(OUT / (stem + ".pdf")).pages
        )
        if re.search(r"UNKNOWN|AUTHOR COMPLETION|confirmation required|\?\?|\ufffd", text):
            raise RuntimeError(f"Unresolved placeholder or glyph in {stem}")
        texts[stem] = text
        log = OUT / (stem + ".log")
        if log.exists():
            log_text = log.read_text(encoding="utf-8", errors="replace")
            if re.search(
                r"Overfull|undefined references|Citation .* undefined|Missing character", log_text
            ):
                raise RuntimeError(f"Unresolved typesetting problem in {stem}")
    # Check the actual PDF hyperlink target; extracted display text may insert
    # whitespace where the long URL wraps across lines.
    urls = set()
    for page in PdfReader(OUT / "Manuscript.pdf").pages:
        for annotation in page.get("/Annots", []):
            action = annotation.get_object().get("/A")
            if action:
                urls.add(str(action.get_object().get("/URI", "")))
    assert expected_url in urls
    author_names = "; ".join(a["name"] for a in CONFIRMATION["authors"])
    for stem in PDFS:
        assert str(PdfReader(OUT / (stem + ".pdf")).metadata.author) == author_names
    expected_author_source = r"\author{"
    main_source = (OUT / "Manuscript.tex").read_text(encoding="utf-8")
    references = (OUT / "references.tex").read_text(encoding="utf-8")
    declarations = (OUT / "declarations.tex").read_text(encoding="utf-8")
    assert expected_author_source in main_source
    if len(CONFIRMATION["authors"]) == 1:
        assert r"\and" not in main_source
        assert CONFIRMATION["authors"][0]["name"] in declarations
        for old_name in ["Sai Kalyani Rachapalli", "Siddhartha Patnala"]:
            assert old_name not in main_source
            assert old_name not in declarations
            assert old_name not in texts["Cover_Letter"]
    citations = []
    for match in re.findall(r"\\cite\{([^}]+)\}", main_source + declarations):
        citations.extend(match.split(","))
    items = re.findall(r"\\bibitem\{([^}]+)\}", references)
    assert set(citations) == set(items)
    assert items == list(dict.fromkeys(citations)), "Reference order must follow first citation"
    assert readiness["abstract_words"] <= 250
    assert len(readiness["highlight_character_counts"]) in range(3, 6)
    assert max(readiness["highlight_character_counts"]) <= 85
    assert 1 <= readiness["keywords"] <= 7
    snapshot = json.loads(
        (ROOT / "paper/submission_applied_energy/protected_evidence_snapshot.json").read_text()
    )
    for name, expected in snapshot["results"].items():
        assert digest(ROOT / name) == expected, name
    assert digest(ROOT / "configs/prereg_b.yaml") == snapshot["prereg_sha256"]
    manifest = json.loads((OUT / "source_manifest.json").read_text())
    for name, expected in manifest["inputs_sha256"].items():
        assert digest(ROOT / name) == expected, name
    old_pdf = ROOT / "reports/review_20261116/PAPER_B_REVIEW.pdf"
    assert digest(old_pdf) == "248ed76834459e1856072b0a95f461c5467078e5237efc6de47e190b4d0801d7"
    save(
        OUT / "rendering_qa.json",
        {
            "visual_review": "All rendered pages reviewed by the preparing agent",
            "documents": rendered,
            "layout_defects_remaining": 0,
            "citation_keys_and_order_verified": len(items),
            "unresolved_placeholders": 0,
            "frozen_results_hashes_verified": len(snapshot["results"]),
            "prereg_hash_verified": snapshot["prereg_sha256"],
            "all_scientific_inputs_hash_verified": True,
            "new_training_or_scoring": False,
        },
    )
    readiness.update(
        {
            "ready_to_submit": not blockers,
            "ready_for_author_review": True,
            "rendering_qa_complete": True,
            "public_benchmark_deposit_confirmed": True,
        }
    )
    save(OUT / "submission_readiness.json", readiness)
    interests = CONFIRMATION["competing_interests_statement"] + "\n"
    (OUT / "Declaration_of_Interests.txt").write_text(interests, encoding="utf-8", newline="\n")
    status_line = (
        "READY FOR SUBMISSION" if not blockers
        else "AUTHOR REVIEW - current journal submission status must be confirmed"
    )
    instructions = f"""SAFE-GRID - APPLIED ENERGY SUBMISSION PACKAGE

Prepared for Full Length Research Article, subscription route.
Current manuscript author: {author_names}
The author declaration, public data access, layout and integrity checks pass.
Status: {status_line}.

1. Manuscript: upload the editable Manuscript_Source.zip and Manuscript.pdf.
   The ZIP contains portable LaTeX, editable tables and every referenced figure.
   PDF alone is not the editable source. If the portal requests files individually,
   unpack this source ZIP, retain tables/ and Figures/, and choose Manuscript.tex
   as the main document. The supplementary .tex is a separate main document.
2. Highlights: Highlights.tex (editable) and Highlights.pdf; Highlights.txt is
   also supplied for copy/paste.
3. Figures: the six numbered vector PDF files under Figures/.
4. Supplementary material: Supplementary_Material.pdf and Supplementary_Tables.zip.
5. Optional encouraged graphical abstract: Graphical_Abstract.pdf or its 1920px PNG.
6. Cover letter: Cover_Letter.pdf; editable source is included in Manuscript_Source.zip.
7. Complete the publisher's declaration-of-interests tool, select nothing to
   declare, and upload the .doc/.docx it generates. Declaration_of_Interests.txt
   provides the exact statement; it does not replace the publisher-generated file.
8. Enter author order and correspondence exactly as on the manuscript title page.
   Corresponding author: {CONFIRMATION["corresponding_author"]}.

Select the subscription route. Do not select paid gold open access, Data in Brief
or MethodsX co-submission. No paid publishing service has been authorized.

Public benchmark, saved predictions and standalone scorer:
{expected_url}
SHA-256: {deposit["sha256"]}
This deposit does not include the private research training implementation.
The benchmark archive is hosted online and is not duplicated in this paper ZIP.

This revision records the requester's 4 December 2026 correction of manuscript
authorship. It does not independently verify past contributions or consent from
previously listed individuals. Current journal submission status has not been
reconfirmed. If the manuscript has already been submitted, follow the journal's
authorship-change process, including required written confirmations and editor
approval, before using the revised author list in the journal system.
The previously released dataset retains its published citation and credits;
changing the manuscript author does not change that separate dataset record.
The historical three-dataset TKDE framework and the present hourly study have
different scopes; no claim of acceptance or editorial endorsement is made.

Publisher guide verified 30 November 2026:
https://www.sciencedirect.com/journal/applied-energy/publish/guide-for-authors
"""
    (OUT / "SUBMISSION_README.txt").write_text(instructions, encoding="utf-8", newline="\n")
    source_entries = {}
    for path in sorted(OUT.rglob("*.tex")):
        source_entries[path.relative_to(OUT).as_posix()] = path.read_bytes()
    for path in sorted((OUT / "Figures").glob("*.pdf")):
        source_entries[path.relative_to(OUT).as_posix()] = path.read_bytes()
    verify_zip(OUT / "Manuscript_Source.zip", source_entries)
    deliverables = [
        "Manuscript.pdf",
        "Manuscript_Source.zip",
        "Highlights.pdf",
        "Highlights.txt",
        "Highlights.tex",
        "Cover_Letter.pdf",
        "Supplementary_Material.pdf",
        "Supplementary_Tables.zip",
        "Graphical_Abstract.pdf",
        "Graphical_Abstract.png",
        "Declaration_of_Interests.txt",
        "SUBMISSION_README.txt",
    ]
    entries = {name: (OUT / name).read_bytes() for name in deliverables}
    entries.update(
        {
            p.relative_to(OUT).as_posix(): p.read_bytes()
            for p in sorted((OUT / "Figures").glob("*.pdf"))
        }
    )
    entries["Abstract.txt"] = (ROOT / "paper/submission_applied_energy/abstract.txt").read_bytes()
    verify_zip(OUT / "Safe-Grid_Applied_Energy_Submission.zip", entries)
    save(
        OUT / "package_checksums.json",
        {
            name: {"sha256": digest(OUT / name), "bytes": (OUT / name).stat().st_size}
            for name in [
                "Safe-Grid_Applied_Energy_Submission.zip",
                "Manuscript_Source.zip",
                "Supplementary_Tables.zip",
            ]
            + [stem + ".pdf" for stem in PDFS]
        },
    )
    print(json.dumps(readiness, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--confirm-visual-review", action="store_true")
    args = parser.parse_args()
    if args.render:
        render()
    if args.confirm_visual_review:
        finalize()
    if not (args.render or args.confirm_visual_review):
        parser.error("Select --render or --confirm-visual-review")
