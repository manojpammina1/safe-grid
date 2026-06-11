# Paid pilot — statement of work (template)

**Offer:** 90-day shadow forecast evaluation for one balancing authority or utility forecasting team.

This is a **shadow-mode forecasting demo** engagement — not a production SCADA integration or guaranteed savings contract.

---

## Scope

| Item | Detail |
|------|--------|
| Duration | 90 calendar days |
| Customer input | Daily CSV: `timestamp`, `demand` (actual), `day_ahead` (operator published forecast) |
| SAFE-GRID output | Weekly interactive dashboard + PDF summary |
| Deployment | Cloud batch scoring **or** optional on-prem Ditto federated node (no raw AMI export) |
| Baseline | Customer's published day-ahead series (same MAE definition as EIA benchmark) |

## Success metric

**Primary:** pooled MAE improvement ≥ **10%** vs operator day-ahead baseline over the 90-day window.

Secondary (reporting only): weekly error breakdown by hour-of-day, peak vs off-peak, and weather-sensitive days.

## Deliverables

1. Weekly PDF report (MAE, bias, worst-day post-mortem)
2. Interactive dashboard (branded Streamlit instance or shared link)
3. Final readout: go / no-go for extended pilot or federated rollout
4. Reproducibility appendix: feature protocol, data handling, audit log (if Ditto node)

## Commercial framing

- **Proxy value** from the public 20-BA benchmark (@ $45/MWh) is for **conversation sizing only** — not guaranteed savings.
- Pilot fee: fixed SaaS for 90 days **or** fraction of projected proxy value (customer choice).
- Weather in pilot: migrate to **forecast weather** inputs before any production claim (demo uses realized LCD temps).

## Data handling

- Customer CSV stays in pilot environment; deleted on request at end of term.
- No redistribution of raw load series.
- Ditto path: only model updates cross the wire — document in SOW annex.

## Out of scope

- Real-time SCADA / EMS integration
- Nodal LMP optimization
- Formal differential privacy product (negative utility in research — see demo FL tab)

---

**Regenerate demo artifacts:** `python scripts/export_demo_data.py` · **Run demo:** `.\make.ps1 demo`
