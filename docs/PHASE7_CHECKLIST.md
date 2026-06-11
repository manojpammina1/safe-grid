# Phase 7 — Paper & commercialization

**Sign-off target:** 2026-06-08 — **IN PROGRESS → artifacts ready**

## 7.1 Paper draft

- [x] Honest narrative locked (`docs/PAPER_DRAFT.md`)
- [x] Main results table generator (`safegrid/reports/tables.py`)
- [x] Figure generators (`safegrid/reports/figures.py`)
- [x] Build script (`scripts/build_paper.py` → `outputs/paper/`, `results/phase7/`)
- [x] LaTeX draft (`paper/safegrid.tex`, `paper/references.bib`)
- [ ] Migrate draft into Word template (`legacy/manuscript/manuscript_v5_final.docx`) — optional if using LaTeX
- [ ] Compile PDF and verify figure paths (`paper/README.md`)
- [ ] Run `scripts/patch_manuscript_v5.py` after docx path confirmed (Word track only)
- [ ] DM+HLN significance table in manuscript body (partial: inline stats in `.tex`; full table optional)

## 7.2 Manuscript corrections

- [x] Update `docs/MANUSCRIPT_CORRECTIONS.md` (571 MWh fair; no 270 MWh)
- [x] Update `docs/manuscript_v5_addendum.md`
- [ ] Professor sign-off on withdrawn 270 MWh leak result

## 7.3 Commercialization demo

- [x] Pitch script (`docs/COMMERCIALIZATION_DEMO.md`)
- [x] One-pager builder (`scripts/build_commercialization_demo.py`)
- [x] Headline metrics JSON + figures in `outputs/commercial_demo/`
- [x] Interactive Streamlit demo (`demo/app.py`, `docs/INTERACTIVE_DEMO_PLAN.md`)
- [ ] Record 15-min walkthrough (optional)
- [ ] Phase B polish: US map, branding, PDF export (see interactive demo plan)

## 7.4 Review bundle sync

```powershell
python scripts/export_results_for_review.py
python scripts/build_paper.py
python scripts/build_commercialization_demo.py
```

## Commands

```powershell
.\make.ps1 phase7-complete          # paper tables + figures + demo
python scripts/build_paper.py
python scripts/build_commercialization_demo.py
```

## Paper story (do not drift)

> Feature-rich day-ahead model beats operator forecast by ~25%; Ditto FL matches centralized LightGBM without sharing raw data; naive FedAvg loses; formal DP is negative; deep baselines appendix-only.

**Status:** Artifacts generated — Word/LaTeX migration pending.
