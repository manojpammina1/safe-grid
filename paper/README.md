# LaTeX manuscript

Source: `safegrid.tex` + `references.bib`

## Prerequisites

- LaTeX distribution (TeX Live, MiKTeX, or MacTeX)
- Figures must exist: run `python scripts/build_paper.py` first (populates `results/phase7/figures/`)

## Compile (from this directory)

```powershell
cd paper
pdflatex safegrid
bibtex safegrid
pdflatex safegrid
pdflatex safegrid
```

Output: `paper/safegrid.pdf`

## Figure paths

Figures are referenced as `../results/phase7/figures/*.png` relative to `paper/`.
If you move the `.tex` file, update `\includegraphics` paths accordingly.

## Before submission

- Replace **Authors TBD** / **Affiliations TBD** in `safegrid.tex`
- Confirm venue template (IEEE, Elsevier, etc.) and restyle if needed
- Add DM+HLN table if venue requires full significance appendix

See `docs/PHASE7_CHECKLIST.md` for remaining tasks.
