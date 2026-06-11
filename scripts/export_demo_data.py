"""Export lightweight JSON bundle for the interactive demo (no large parquet in git)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "demo" / "data"
PRED = ROOT / "outputs" / "eia930_baseline_comparison" / "test_predictions.parquet"

# One calendar week in 2024 test holdout for forecast explorer
DEMO_START = "2024-01-08"
DEMO_END = "2024-01-14"


def _read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _export_timeseries_sample() -> None:
    if not PRED.exists():
        print(f"SKIP timeseries (missing {PRED})")
        return
    df = pd.read_parquet(PRED)
    df = df[df["model"].isin(["lightgbm", "day_ahead"])].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    mask = (df["timestamp"] >= DEMO_START) & (df["timestamp"] <= f"{DEMO_END} 23:59:59")
    sample = df.loc[mask]
    rows = []
    for _, r in sample.iterrows():
        rows.append(
            {
                "timestamp": r["timestamp"].isoformat(),
                "ba_id": r["ba_id"],
                "y_true": float(r["y_true"]),
                "y_pred": float(r["y_pred"]),
                "model": r["model"],
            }
        )
    (OUT / "timeseries_sample.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"OK timeseries_sample.json ({len(rows)} rows, {DEMO_START}..{DEMO_END})")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    copies = [
        (RESULTS / "phase3/fl_comparison_table.json", "fl_comparison.json"),
        (RESULTS / "phase6/economic_value.json", "economic_value.json"),
        (RESULTS / "phase4/dp_epsilon_frontier.json", "dp_frontier.json"),
        (RESULTS / "phase6/shap_summary.json", "shap_summary.json"),
        (RESULTS / "phase2/baseline_comparison.json", "baseline_comparison.json"),
    ]
    for src, name in copies:
        if src.exists():
            (OUT / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"OK {name}")
        else:
            print(f"SKIP missing {src}")

    shap_csv = RESULTS / "phase6/shap_feature_ranking.csv"
    if shap_csv.exists():
        df = pd.read_csv(shap_csv)
        (OUT / "shap_ranking.json").write_text(df.to_json(orient="records"), encoding="utf-8")
        print("OK shap_ranking.json")

    _export_timeseries_sample()

    manifest = {
        "generated_from": "scripts/export_demo_data.py",
        "timeseries_window": {"start": DEMO_START, "end": DEMO_END},
        "test_holdout": "2024-01-01 to 2024-11-30 (fair day-ahead h=24)",
        "n_balancing_authorities": 20,
        "data_source": "public EIA-930 bulk + NOAA LCD",
        "weather_note": "realized LCD temperatures (weather/proxy features)",
        "mode": "shadow-mode forecasting demo — not production pilot infrastructure",
        "sources": [c[1] for c in copies],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
