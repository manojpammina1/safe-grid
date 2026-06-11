# Interactive demo plan — commercialization

**Goal:** Replace slide-only pitches with a **live, explorable shadow-mode forecasting demo** that proves value in 5–15 minutes and scales to paid pilots.

**Prototype:** `demo/app.py` (Streamlit) · **Data:** `demo/data/` (exported via `scripts/export_demo_data.py`)

---

## Why interactive beats slides

| Slides | Interactive demo |
|--------|------------------|
| Static MAE numbers | Drag price slider → see $ impact per BA |
| “We beat EIA” claim | Playback actual vs forecast for *their* BA and week |
| FL/DP hand-waving | Toggle FedAvg vs Ditto vs Local with real MAE |
| SHAP screenshot | Explore feature ranking + banned-feature protocol |
| Generic ROI | Calculator scaled from validated 20-BA results |

**Commercial hook:** Prospects upload their CSV for instant operator MAE; utilities see shadow-mode deployment path.

---

## Demo architecture (3 layers)

```mermaid
flowchart TB
  subgraph data [Data layer]
    R[results/ curated JSON]
    P[test_predictions.parquet]
    E[export_demo_data.py]
    D[demo/data/ lightweight bundle]
    R --> E
    P --> E
    E --> D
  end

  subgraph app [Experience layer]
    S[Streamlit demo/app.py]
    D --> S
  end

  subgraph deploy [Deployment layer]
    L[Local laptop sales call]
    C[Docker / Streamlit Cloud]
    K[Customer pilot shadow API]
    S --> L
    S --> C
    S --> K
  end
```

---

## Current prototype (Phase A — sales-safe)

Seven tabs, all backed by **real experiment artifacts**:

1. **Overview** — headline KPIs + Plotly MAE comparison + artifact provenance panel
2. **Your BA shadow MAE** — CSV upload (`timestamp`, `demand`, `day_ahead`) → instant MAE
3. **BA explorer** — 20-BA improvement ranking; price presets $35/$45/$55
4. **Forecast playback** — Jan 8–14 2024 sample week; actual vs EIA vs LightGBM; day slider
5. **Explainability** — SHAP bars + allowed/banned feature callout (weather/proxy features)
6. **FL & privacy playground** — algorithm radio + participation slider + DP ε slider
7. **ROI calculator** — proxy annual value + paid pilot outline

Sidebar: customer logo slot, guided 5-stop tour, Markdown leave-behind download.

**Run:**
```powershell
pip install -e ".[demo]"
python scripts/export_demo_data.py
.\make.ps1 demo
```

---

## Phase B — Polish for sales (remaining)

| Item | Status |
|------|--------|
| CSV upload (“Your BA”) | Done |
| Customer logo slot | Done (sidebar uploader) |
| Guided 5-stop tour | Done |
| Markdown leave-behind | Done |
| US BA map | Planned — needs EIA BA geojson |
| PDF export | Planned — Markdown download ships first |
| Custom favicon | Planned |

---

## Phase C — Deployable demo shell

| Option | Use case | Status |
|--------|----------|--------|
| **Docker** | `docker run -p 8501:8501 safegrid-demo` for conferences | `demo/Dockerfile` |
| **Streamlit Community Cloud** | Public link — entrypoint `demo/app.py` | Documented in `demo/README.md` |
| **Static export** | Plotly + HTML bundle for offline USB / air-gapped utility IT |
| **FastAPI backend** | Same data APIs; React front-end for enterprise UI standards |

**Security for commercialization:**
- Demo uses **public EIA data only** (no customer PII)
- Pilot mode = separate env with customer parquet behind auth
- Never ship `data/processed/` in public container — only `demo/data/`

---

## Phase D — Customer pilot (commercialization core)

Shadow forecasting pipeline:

```
Customer day-ahead CSV (daily) ──► SAFE-GRID batch predict ──► Dashboard MAE vs operator
                                      │
                                      └── Ditto node on-prem (optional FL)
```

**Success metrics for pilot contract:**
- ≥10% pooled MAE win vs published day-ahead (90 days)
- Weekly interactive report (this demo, customer-branded)
- Optional: federated node — zero raw export audit log

**Pricing narrative tied to demo:**
- ROI tab output → “at your $X/MWh and N BAs, error reduction ≈ $Y/yr”
- Pilot fee = fraction of projected value or fixed SaaS per BA/month

---

## Demo script (15 min — interactive)

| Min | Tab | Action |
|-----|-----|--------|
| 0–2 | Overview | Show 25% MAE win + **proxy** $1.5B metric (not guaranteed savings) |
| 2–5 | Your BA shadow MAE | Upload their CSV; show operator MAE baseline |
| 5–8 | BA explorer | Price preset at their wholesale proxy; highlight their BA row |
| 8–10 | Explainability | “Operator forecast + 24h lags — no cheating with same-hour demand” |
| 10–12 | FL & privacy | Ditto vs FedAvg toggle; ε slider → utility collapse (30 sec) |
| 12–15 | ROI + pilot | Enter their BA count; show pilot proposal bullets |

**Do not open:** N-HiTS/Chronos (appendix); deep DP discussion >1 min.

---

## Relationship to existing assets

| Asset | Role in interactive demo |
|-------|--------------------------|
| `results/phase3/fl_comparison_table.json` | MAE bar + FL playground |
| `results/phase6/economic_value.json` | BA explorer + ROI |
| `results/phase6/shap_feature_ranking.csv` | Explainability tab |
| `results/phase4/dp_epsilon_frontier.json` | Privacy slider |
| `test_predictions.parquet` | Forecast playback (sample exported to JSON) |
| `docs/COMMERCIALIZATION_DEMO.md` | Talk track (slides optional as backup) |

---

## Optional: Cursor Canvas (internal only)

For **internal** professor review in Cursor IDE, a `.canvas.tsx` can mirror KPIs — not for customer deployment. **Customer-facing = Streamlit/Docker.**

---

## Commands reference

```powershell
python scripts/export_demo_data.py    # refresh demo/data/
.\make.ps1 demo                       # launch Streamlit
.\make.ps1 phase7-complete            # paper figures (backup static assets)
python scripts/build_commercialization_demo.py  # one-pager PDF backup
```

---

## Success criteria

- [x] Price slider does not crash (presets $35/$45/$55 + dynamic fallback)
- [x] `demo/data/` committed lightweight bundle
- [x] `pip install -e ".[demo]"` verified
- [x] CSV upload for prospect operator MAE
- [x] Docker + Streamlit Cloud deploy docs
- [x] Pilot SOW template (`docs/PAID_PILOT_SOW.md`)
- [ ] Prospect can select their BA and see forecast playback without you speaking
- [ ] ROI calculator produces credible $ range in <30 s
- [ ] Demo survives 20 min random clicking (sales gate)
- [ ] Public demo URL live on Streamlit Cloud

**Status:** Phase A sales-safe · Phase B partial · Phase C Docker ready
