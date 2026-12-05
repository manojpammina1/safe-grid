"""Phase 7 — regenerate paper figures, tables, and draft bundle."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "paper"
RES_PHASE7 = ROOT / "results" / "phase7"
PAPER_DRAFT = ROOT / "docs" / "PAPER_DRAFT.md"


def _copy_shap_if_missing() -> None:
    src = ROOT / "outputs" / "eia930_phase6" / "shap_bar_lightgbm.png"
    dst = OUT / "figures" / "fig_shap_bar_phase6.png"
    if src.exists() and not (OUT / "figures" / "fig_shap_ranking.png").exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _write_manifest(written_tables: list[Path], written_figs: list[Path]) -> None:
    manifest = {
        "tables": [str(p.relative_to(ROOT)) for p in written_tables],
        "figures": [str(p.relative_to(ROOT)) for p in written_figs],
        "draft": str(PAPER_DRAFT.relative_to(ROOT)) if PAPER_DRAFT.exists() else None,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _sync_to_results() -> None:
    if not OUT.exists():
        return
    if RES_PHASE7.exists():
        shutil.rmtree(RES_PHASE7)
    shutil.copytree(OUT, RES_PHASE7)
    print(f"Synced -> {RES_PHASE7.relative_to(ROOT)}/")


def main() -> int:
    from safegrid.reports.figures import write_all_figures
    from safegrid.reports.tables import write_all_tables

    tables_dir = OUT / "tables"
    figures_dir = OUT / "figures"
    written_tables = write_all_tables(tables_dir)
    written_figs = write_all_figures(figures_dir)
    _copy_shap_if_missing()

    if PAPER_DRAFT.exists():
        shutil.copy2(PAPER_DRAFT, OUT / "PAPER_DRAFT.md")

    tex_src = ROOT / "paper" / "safegrid.tex"
    if tex_src.exists():
        shutil.copy2(tex_src, OUT / "safegrid.tex")
        bib = ROOT / "paper" / "references.bib"
        if bib.exists():
            shutil.copy2(bib, OUT / "references.bib")

    _write_manifest(written_tables, written_figs)
    _sync_to_results()

    print("Phase 7 paper bundle:")
    for p in written_tables + written_figs:
        print(f"  {p.relative_to(ROOT)}")
    if PAPER_DRAFT.exists():
        print(f"  {OUT.relative_to(ROOT)}/PAPER_DRAFT.md")
    print(f"  {OUT.relative_to(ROOT)}/manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
