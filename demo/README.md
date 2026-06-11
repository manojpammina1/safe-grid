# Shadow-mode forecasting demo

Streamlit app for professor review, conference booths, and pilot conversations.  
**Not a production product** until paid pilot infrastructure exists.

## Setup

```powershell
pip install -e ".[demo]"
# Optional refresh (requires local results/):
python scripts/export_demo_data.py
```

`demo/data/` is a **committed lightweight bundle** — the app runs offline without regenerating.  
Re-export only when experiment results change.

## Run (local)

```powershell
.\make.ps1 demo
# or:
streamlit run demo/app.py
```

Opens at http://localhost:8501

**Sales gate:** no live sales call until the app survives 20 minutes of random clicking.

## Deploy

### Docker (conference / laptop)

```powershell
docker build -f demo/Dockerfile -t safegrid-demo .
docker run -p 8501:8501 safegrid-demo
```

Port publishing uses Docker `-p` (host:container). See [Docker port docs](https://docs.docker.com/engine/network/port-publishing/).

### Streamlit Community Cloud (public link)

1. Push repo to GitHub (ensure `demo/data/` is committed).
2. [Share your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app) → select repo, branch, entrypoint **`demo/app.py`**.
3. Add `pip install -e ".[demo]"` in Cloud **Advanced settings → Python dependencies** if needed (or rely on `pyproject.toml` extras).

## Sections

| Tab | Purpose |
|-----|---------|
| Overview | KPI cards + MAE bar + artifact provenance |
| Your BA shadow MAE | **CSV upload** — instant operator MAE (buyer hook) |
| BA explorer | Per-BA improvement; price presets $35/$45/$55 |
| Forecast playback | Actual vs EIA vs LightGBM sample week |
| Explainability | SHAP + fair protocol |
| FL & privacy | Algorithm toggle + DP ε slider |
| ROI calculator | Proxy value estimator + paid pilot outline |

Sidebar: optional customer logo, guided 5-stop tour, Markdown leave-behind download.

## Commercialization

- Plan: `docs/INTERACTIVE_DEMO_PLAN.md`
- Pilot SOW: `docs/PAID_PILOT_SOW.md`
- Outreach: `docs/OUTREACH_TARGETS.md`
