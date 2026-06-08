"""Phase 6: SHAP on fair LightGBM + MAE→USD economic value."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safegrid.config.logging_config import get_logger, setup_logging
from safegrid.data.builder import chronological_splits
from safegrid.evaluation.economic import economic_value_from_predictions
from safegrid.evaluation.explainability import (
    compute_lightgbm_shap,
    fit_lightgbm_median_for_shap,
    save_shap_bar_plot,
)

logger = get_logger("scripts.run_phase6")

OUT_DIR = ROOT / "outputs" / "eia930_phase6"
PRED_PATH = ROOT / "outputs" / "eia930_baseline_comparison" / "test_predictions.parquet"
DATA_PATH = ROOT / "data" / "processed" / "eia930_featured.parquet"
PRICE_DEFAULT = 45.0


def _write_economic_md(payload: dict, path: Path) -> None:
    p = payload["pooled"]
    lines = [
        "# Economic value — LightGBM vs EIA day-ahead",
        "",
        f"**Protocol:** fair day-ahead · **Price proxy:** ${PRICE_DEFAULT}/MWh (sensitivity below)",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        f"| EIA day-ahead MAE (MWh) | {p['baseline_mae_mwh']:.1f} |",
        f"| LightGBM MAE (MWh) | {p['challenger_mae_mwh']:.1f} |",
        f"| MAE improvement | {p['pct_mae_improvement']:.1f}% |",
        f"| Error reduction (eval period, MWh) | {p['mwh_error_reduction_total']:,.0f} |",
        f"| Calendar hours in test | {p.get('calendar_hours', 0):,.0f} |",
        f"| BAs | {p.get('n_balancing_authorities', 20)} |",
        f"| Error reduction (annualized portfolio, MWh) | {p['mwh_error_reduction_annualized']:,.0f} |",
        f"| Value @ ${PRICE_DEFAULT}/MWh (annualized) | **${p['usd_value_annualized']:,.0f}** |",
        "",
        "## Price sensitivity (annualized USD)",
        "",
        "| $/MWh | Annualized value |",
        "|------:|----------------:|",
    ]
    for price, vals in sorted(p["price_sensitivity_usd"].items(), key=lambda x: float(x[0])):
        lines.append(f"| {price} | ${vals['usd_annualized']:,.0f} |")
    lines.extend(["", p["method_note"], ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    setup_logging(level="INFO", log_dir=ROOT / "logs", run_name="phase6_complete")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PRED_PATH.exists():
        logger.error("Missing %s — run .\\make.ps1 phase2-eval first", PRED_PATH)
        return 1
    if not DATA_PATH.exists():
        logger.error("Missing %s", DATA_PATH)
        return 1

    # --- Economic value from saved baseline predictions ---
    import pandas as pd

    pred_df = pd.read_parquet(PRED_PATH)
    econ = economic_value_from_predictions(
        pred_df,
        challenger="lightgbm",
        baseline="day_ahead",
        price_per_mwh=PRICE_DEFAULT,
    )
    econ_path = OUT_DIR / "economic_value.json"
    econ_path.write_text(json.dumps(econ, indent=2, default=str), encoding="utf-8")
    _write_economic_md(econ, OUT_DIR / "economic_value.md")
    logger.info(
        "Economic value: %.1f%% MAE win -> $%.0f/yr @ $%s/MWh",
        econ["pooled"]["pct_mae_improvement"],
        econ["pooled"]["usd_value_annualized"],
        PRICE_DEFAULT,
    )

    # --- SHAP on fair LightGBM ---
    df = pd.read_parquet(DATA_PATH)
    train, val, test = chronological_splits(df, train_end="2023-06-30", val_end="2023-12-31")
    fit_train = pd.concat([train, val], ignore_index=True)

    model, feature_cols, _ = fit_lightgbm_median_for_shap(fit_train, seed=0)
    shap_result = compute_lightgbm_shap(
        model,
        feature_cols,
        fit_train,
        test,
        seed=0,
    )
    ranking = shap_result["feature_ranking"]
    ranking_path = OUT_DIR / "shap_feature_ranking.csv"
    ranking.to_csv(ranking_path, index=False)
    save_shap_bar_plot(ranking, OUT_DIR / "shap_bar_lightgbm.png")

    shap_summary = {
        "model": "lightgbm_quantile",
        "protocol": "fair_day_ahead",
        "quantile": 0.5,
        "n_background": shap_result["n_background"],
        "n_explained": shap_result["n_explained"],
        "top_features": shap_result["top_features"],
    }
    (OUT_DIR / "shap_summary.json").write_text(json.dumps(shap_summary, indent=2), encoding="utf-8")

    summary = {
        "economic_value": econ["pooled"],
        "shap_top5": shap_result["top_features"][:5],
        "artifacts": {
            "economic_value_json": str(econ_path),
            "economic_value_md": str(OUT_DIR / "economic_value.md"),
            "shap_ranking_csv": str(ranking_path),
            "shap_bar_png": str(OUT_DIR / "shap_bar_lightgbm.png"),
        },
    }
    (OUT_DIR / "phase6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    logger.info("Phase 6 complete -> %s", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
