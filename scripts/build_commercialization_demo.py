"""Build one-page commercial demo pack from curated results."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from safegrid.reports.tables import multiseed_mae_std

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "outputs" / "commercial_demo"
TEMPLATE = ROOT / "docs" / "COMMERCIALIZATION_DEMO.md"


def _headline_metrics() -> dict:
    lgbm = json.loads((RESULTS / "phase2/lightgbm_metrics_seed0.json").read_text(encoding="utf-8"))
    lgbm_mae = lgbm.get("metrics", {}).get("mae") or lgbm.get("metrics", {}).get("pooled", {}).get("mae")

    baseline = json.loads((RESULTS / "phase2/baseline_comparison.json").read_text(encoding="utf-8"))
    eia_mae = baseline["pooled_test"]["day_ahead"]["mae"]

    ditto = json.loads((RESULTS / "phase3/fl_metrics_ditto_multiseed.json").read_text(encoding="utf-8"))
    ditto_mae, ditto_std = multiseed_mae_std(ditto)

    econ = json.loads((RESULTS / "phase6/economic_value.json").read_text(encoding="utf-8"))
    pooled = econ["pooled"]

    shap = (RESULTS / "phase6/shap_feature_ranking.csv").read_text(encoding="utf-8").strip().split("\n")[1]

    return {
        "lightgbm_mae": lgbm_mae,
        "eia_mae": eia_mae,
        "pct_improvement": pooled["pct_mae_improvement"],
        "usd_annualized": pooled["usd_value_annualized"],
        "ditto_mae": ditto_mae,
        "ditto_std": ditto_std,
        "top_shap_line": shap,
    }


def _render_one_pager(m: dict) -> str:
    ditto_str = f"{m['ditto_mae']:.1f} +/- {m['ditto_std']:.1f}" if m.get("ditto_std") else f"{m['ditto_mae']:.1f}"
    return f"""# SAFE-GRID — Shadow-mode forecasting demo (one-pager)

**Audience:** utility / ISO stakeholders · **Task:** day-ahead load forecast (h=24) · **Coverage:** 20 EIA balancing authorities · **Mode:** research demo, not production product

## Headline

| Metric | Value |
|--------|------:|
| EIA published day-ahead MAE | {m['eia_mae']:.1f} MWh |
| SAFE-GRID LightGBM MAE | **{m['lightgbm_mae']:.1f} MWh** |
| Improvement | **{m['pct_improvement']:.1f}%** |
| Proxy portfolio value @ $45/MWh (not guaranteed) | **${m['usd_annualized']:,.0f}/yr** |
| Ditto FL (no raw data sharing) | **{ditto_str} MWh** |

## Value proposition

1. **Beat the operator forecast** — feature-rich gradient boosting cuts MAE ~25% vs EIA day-ahead on 2024 holdout.
2. **Federated deployment** — Ditto personalization matches centralized LightGBM while keeping load data on-premise.
3. **Explainable** — operator forecast + lag/weather features drive predictions (SHAP); no prohibited same-day peek features.
4. **Honest limits** — formal client-level DP destroys utility; naive FedAvg underperforms local models on heterogeneous BAs.

## Demo flow (15 min)

1. Show fair protocol (`configs/forecast_task.yaml`) — no `demand_lag_1`.
2. Bar chart: `outputs/paper/figures/fig_mae_comparison.png`.
3. SHAP: `results/phase6/shap_feature_ranking.csv` — top driver `demand_forecast` (~71%).
4. Economic slide: `results/phase6/economic_value.md`.
5. FL story: Local MLP best; Ditto ≈ LightGBM; FedAvg ~809 MWh (personalization required).
6. **Do not lead with** N-HiTS/Chronos (appendix) or DP ε sweep (negative result).

## Artifacts in this folder

- `ONE_PAGER.md` — this file
- `figures/` — copied from paper build
- `metrics_summary.json` — machine-readable headlines

Regenerate: `python scripts/build_commercialization_demo.py`
"""


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = _headline_metrics()
    (OUT / "metrics_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUT / "ONE_PAGER.md").write_text(_render_one_pager(metrics), encoding="utf-8")

    if TEMPLATE.exists():
        shutil.copy2(TEMPLATE, OUT / "COMMERCIALIZATION_DEMO.md")

    fig_src = ROOT / "outputs" / "paper" / "figures"
    fig_dst = OUT / "figures"
    if fig_src.exists():
        if fig_dst.exists():
            shutil.rmtree(fig_dst)
        shutil.copytree(fig_src, fig_dst)

    for src in [
        RESULTS / "phase6/economic_value.md",
        RESULTS / "phase6/shap_feature_ranking.csv",
    ]:
        if src.exists():
            shutil.copy2(src, OUT / src.name)

    print(f"Commercial demo -> {OUT.relative_to(ROOT)}/")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
