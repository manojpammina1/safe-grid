"""Phase 7 — figure generation from curated `results/` bundle."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from safegrid.reports.tables import multiseed_mae_std

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

# Consistent palette
COLOR_CHAMPION = "#2563eb"
COLOR_FL = "#059669"
COLOR_BASELINE = "#64748b"
COLOR_NEGATIVE = "#dc2626"


def _load_json(rel: str) -> dict | list | None:
    path = RESULTS / rel
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _mae_bars_data() -> list[tuple[str, float, float | None, str]]:
    """(label, mae, err, color) sorted by MAE."""
    items: list[tuple[str, float, float | None, str]] = []

    def add(label: str, mae: float | None, err: float | None = None, color: str = COLOR_BASELINE) -> None:
        if mae is not None:
            items.append((label, mae, err, color))

    local = _load_json("phase3/fl_metrics_local_multiseed.json")
    mae, std = multiseed_mae_std(local if isinstance(local, dict) else None)
    add("Local MLP", mae, std, COLOR_FL)

    ditto = _load_json("phase3/fl_metrics_ditto_multiseed.json")
    mae, std = multiseed_mae_std(ditto if isinstance(ditto, dict) else None)
    add("Ditto FL", mae, std, COLOR_FL)

    lgbm = _load_json("phase2/lightgbm_metrics_seed0.json")
    if lgbm:
        m = lgbm.get("metrics", {}).get("mae") or lgbm.get("metrics", {}).get("pooled", {}).get("mae")
        add("LightGBM", m, None, COLOR_CHAMPION)

    baseline = _load_json("phase2/baseline_comparison.json")
    if baseline:
        da = baseline.get("pooled_test", {}).get("day_ahead", {})
        add("EIA day-ahead", da.get("mae"), None, COLOR_BASELINE)

    fedavg = _load_json("phase3/fl_metrics_multiseed.json")
    mae, std = multiseed_mae_std(fedavg if isinstance(fedavg, dict) else None)
    add("FedAvg FL", mae, std, COLOR_NEGATIVE)

    items.sort(key=lambda x: x[1])
    return items


def plot_mae_comparison(out_path: Path) -> Path | None:
    data = _mae_bars_data()
    if not data:
        return None
    labels = [d[0] for d in data]
    maes = [d[1] for d in data]
    errs = [d[2] if d[2] is not None else 0 for d in data]
    colors = [d[3] for d in data]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(labels))
    ax.bar(x, maes, yerr=errs, capsize=4, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Pooled test MAE (MWh)")
    ax.set_title("Day-ahead load forecast accuracy (fair protocol, 20 BAs)")
    ax.axhline(571.5, color=COLOR_CHAMPION, ls="--", lw=0.8, alpha=0.5, label="LightGBM ref.")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shap_ranking(out_path: Path, *, top_k: int = 12) -> Path | None:
    csv_path = RESULTS / "phase6/shap_feature_ranking.csv"
    if not csv_path.exists():
        return None
    ranking = pd.read_csv(csv_path).head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, top_k * 0.4)))
    ax.barh(ranking["feature"], ranking["pct_of_total"], color=COLOR_CHAMPION)
    ax.set_xlabel("Share of total |SHAP| (%)")
    ax.set_title("LightGBM feature drivers (fair day-ahead)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dp_frontier(out_path: Path) -> Path | None:
    data = _load_json("phase4/dp_epsilon_frontier.json")
    if not data:
        return None
    pts = [
        (p["target_epsilon"], p["pooled_mae"])
        for p in data.get("frontier", [])
        if p.get("target_epsilon") is not None and p.get("pooled_mae") is not None
    ]
    if not pts:
        return None
    eps_vals, maes = zip(*sorted(pts, key=lambda x: x[0], reverse=True))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(eps_vals, maes, "o-", color=COLOR_NEGATIVE, markersize=6)
    ax.set_xlabel("Privacy budget ε")
    ax.set_ylabel("Pooled MAE (MWh, log scale)")
    ax.set_title("DP-FedAvg utility collapse (client-level DP)")
    ax.invert_xaxis()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_economic_value(out_path: Path) -> Path | None:
    data = _load_json("phase6/economic_value.json")
    if not data:
        return None
    sens = data.get("pooled", {}).get("price_sensitivity_usd", {})
    if not sens:
        return None
    prices = sorted(float(k) for k in sens)
    values = [sens[str(p)]["usd_annualized"] / 1e9 for p in prices]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([f"${p:.0f}" for p in prices], values, color=COLOR_CHAMPION)
    ax.set_ylabel("Annualized value ($B/yr)")
    ax.set_xlabel("Price proxy ($/MWh)")
    ax.set_title("Portfolio value of 25% MAE improvement (20 BAs)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_all_figures(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("fig_mae_comparison.png", plot_mae_comparison),
        ("fig_shap_ranking.png", plot_shap_ranking),
        ("fig_dp_frontier.png", plot_dp_frontier),
        ("fig_economic_value.png", plot_economic_value),
    ]
    written: list[Path] = []
    for name, fn in specs:
        p = fn(out_dir / name)
        if p is not None:
            written.append(p)
    return written
