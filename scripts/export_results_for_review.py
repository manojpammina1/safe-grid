"""Export curated experiment results from outputs/ to results/ for git review."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RES = ROOT / "results"

# (source relative to outputs/, dest relative to results/)
COPIES: list[tuple[str, str]] = [
    ("eia930_lightgbm/metrics_seed0.json", "phase2/lightgbm_metrics_seed0.json"),
    ("eia930_fl_comparison/fl_comparison_table.json", "phase3/fl_comparison_table.json"),
    ("eia930_fl_comparison/fl_comparison_table.md", "phase3/fl_comparison_table.md"),
    ("eia930_fl_mlp_fedavg/fl_metrics.json", "phase3/fl_metrics_fedavg.json"),
    ("eia930_fl_mlp_fedavg_multiseed/fl_metrics_multiseed.json", "phase3/fl_metrics_multiseed.json"),
    ("eia930_fl_mlp_local_multiseed/fl_metrics_multiseed.json", "phase3/fl_metrics_local_multiseed.json"),
    ("eia930_fl_mlp_ditto_multiseed/fl_metrics_multiseed.json", "phase3/fl_metrics_ditto_multiseed.json"),
    ("fl_hparam_tune/grid_results.json", "phase3/fl_hparam_grid.json"),
    ("eia930_dp_fedavg_sweep/dp_epsilon_frontier.json", "phase4/dp_epsilon_frontier.json"),
    ("eia930_dp_fedavg_smoke/dp_epsilon_frontier.json", "phase4/dp_epsilon_frontier_smoke.json"),
    ("eia930_fl_compression_sweep/compression_frontier.json", "phase5/compression_frontier.json"),
    ("eia930_fl_compression_comparison/compression_comparison.json", "phase5/compression_comparison.json"),
    ("eia930_fl_compression_comparison/compression_comparison.md", "phase5/compression_comparison.md"),
    ("eia930_nhits_multiseed/metrics_multiseed.json", "phase2/nhits_metrics_multiseed.json"),
    ("eia930_chronos/metrics_seed0.json", "phase2/chronos_metrics_seed0.json"),
    ("week8_decision/week8_decision.json", "phase2/week8_decision.json"),
    ("eia930_baseline_comparison/baseline_comparison.json", "phase2/baseline_comparison.json"),
    ("eia930_phase6/economic_value.json", "phase6/economic_value.json"),
    ("eia930_phase6/economic_value.md", "phase6/economic_value.md"),
    ("eia930_phase6/shap_summary.json", "phase6/shap_summary.json"),
    ("eia930_phase6/shap_feature_ranking.csv", "phase6/shap_feature_ranking.csv"),
    ("eia930_phase6/phase6_summary.json", "phase6/phase6_summary.json"),
]


def _slim_fl_metrics(src: Path, dst: Path) -> None:
    """Keep config summary + results only (drop huge per-BA if needed)."""
    payload = json.loads(src.read_text(encoding="utf-8"))
    slim = {
        "experiment": payload.get("config", {}).get("experiment", {}),
        "n_clients": payload.get("n_clients"),
        "feature_cols": payload.get("feature_cols"),
        "results": payload.get("results", {}),
    }
    dst.write_text(json.dumps(slim, indent=2, default=str), encoding="utf-8")


def main() -> int:
    if RES.exists():
        shutil.rmtree(RES)
    RES.mkdir(parents=True)

    for src_rel, dst_rel in COPIES:
        src = OUT / src_rel
        dst = RES / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            print(f"SKIP missing: {src_rel}")
            continue
        if src_rel.endswith("fl_metrics_fedavg.json"):
            _slim_fl_metrics(src, dst)
        else:
            shutil.copy2(src, dst)
        print(f"OK {dst_rel}")

    summary = _build_summary()
    (RES / "REVIEW_SUMMARY.md").write_text(summary, encoding="utf-8")
    (RES / "README.md").write_text(_readme_text(), encoding="utf-8")
    _copy_phase7_artifacts()
    print("Wrote results/REVIEW_SUMMARY.md")
    return 0


def _copy_phase7_artifacts() -> None:
    """Sync paper bundle into results/phase7/ when build_paper has been run."""
    paper = ROOT / "outputs" / "paper"
    if not paper.exists():
        return
    dest = RES / "phase7"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(paper, dest)
    print("OK results/phase7/ (from outputs/paper/)")


def _readme_text() -> str:
    return """# Results bundle (tracked for review)

This folder holds **curated experiment outputs** copied from `outputs/` (which stays gitignored).

| Path | Description |
|------|-------------|
| `REVIEW_SUMMARY.md` | One-page headline metrics for professor review |
| `phase2/` | LightGBM baseline, N-HiTS, Chronos, Week 8 decision |
| `phase3/` | FL comparison table, FedAvg metrics, hyperparameter grid |
| `phase4/` | DP-FedAvg ε frontier |
| `phase5/` | Communication compression frontier and comparison |
| `phase6/` | SHAP feature ranking + economic value (MAE→USD) |
| `phase7/` | Paper tables, figures, draft (after `build_paper.py`) |

Regenerate after new runs:

```powershell
python scripts/export_results_for_review.py
```
"""


def _build_summary() -> str:
    lines = [
        "# SAFE-GRID — Results bundle for review",
        "",
        "Curated metrics from Phases 2–5 (EIA-930, 20 balancing authorities, 2024 test holdout).",
        "Regenerate: `python scripts/export_results_for_review.py`",
        "",
        "## Phase 2 — Centralized baselines",
        "",
        "| Model | Pooled test MAE (MWh) | File |",
        "|-------|----------------------:|------|",
    ]

    lgbm = RES / "phase2/lightgbm_metrics_seed0.json"
    if lgbm.exists():
        m = json.loads(lgbm.read_text(encoding="utf-8"))
        metrics = m.get("metrics", {})
        mae = metrics.get("mae") or metrics.get("pooled", {}).get("mae")
        if mae is not None:
            lines.append(f"| **LightGBM (champion)** | **{mae:.1f}** | `phase2/lightgbm_metrics_seed0.json` |")

    nhits = RES / "phase2/nhits_metrics_multiseed.json"
    if nhits.exists():
        s = json.loads(nhits.read_text(encoding="utf-8")).get("summary", {}).get("mae", {})
        if s.get("mean") is not None:
            std = s.get("std")
            label = f"{s['mean']:.1f} ± {std:.1f}" if std is not None else f"{s['mean']:.1f}"
            lines.append(f"| N-HiTS (appendix) | {label} | `phase2/nhits_metrics_multiseed.json` |")

    chronos = RES / "phase2/chronos_metrics_seed0.json"
    if chronos.exists():
        m = json.loads(chronos.read_text(encoding="utf-8")).get("metrics", {})
        if m.get("mae") is not None:
            lines.append(f"| Chronos (appendix) | {m['mae']:.1f} | `phase2/chronos_metrics_seed0.json` |")

    w8 = RES / "phase2/week8_decision.json"
    if w8.exists():
        d = json.loads(w8.read_text(encoding="utf-8"))
        lines.extend(
            [
                "",
                f"**Week 8 champion:** {d.get('champion', 'n/a')} — criterion: {d.get('criterion', '')}",
            ]
        )

    cmp_md = RES / "phase3/fl_comparison_table.md"
    if cmp_md.exists():
        lines.extend(["", "## Phase 3 — Federated learning", ""])
        lines.append(cmp_md.read_text(encoding="utf-8").strip())

    dp = RES / "phase4/dp_epsilon_frontier.json"
    if dp.exists():
        lines.extend(["", "## Phase 4 — DP-FedAvg ε frontier", ""])
        lines.append("| ε | Pooled MAE (MWh) |")
        lines.append("|---|----------------:|")
        for pt in json.loads(dp.read_text(encoding="utf-8")).get("frontier", []):
            eps = pt.get("target_epsilon") or "∞"
            mae = pt.get("pooled_mae")
            lines.append(f"| {eps} | {mae:,.0f} |" if mae else f"| {eps} | n/a |")

    comp = RES / "phase5/compression_frontier.json"
    if comp.exists():
        lines.extend(["", "## Phase 5 — Communication compression", ""])
        lines.append("| Method | MAE (MWh) | Comm savings % |")
        lines.append("|--------|----------:|---------------:|")
        for pt in json.loads(comp.read_text(encoding="utf-8")).get("frontier", []):
            lines.append(
                f"| {pt.get('spec', pt.get('label'))} | {pt.get('pooled_mae', 0):.0f} | "
                f"{pt.get('comm_savings_pct', 0):.1f} |"
            )

    p6 = RES / "phase6/phase6_summary.json"
    if p6.exists():
        s6 = json.loads(p6.read_text(encoding="utf-8"))
        ev = s6.get("economic_value", {})
        lines.extend(
            [
                "",
                "## Phase 6 — Explainability & economic value",
                "",
                f"- **MAE improvement vs EIA day-ahead:** {ev.get('pct_mae_improvement', 0):.1f}%",
                f"- **Annualized value @ ${ev.get('price_per_mwh_default', 45):.0f}/MWh:** "
                f"${ev.get('usd_value_annualized', 0):,.0f}",
                f"- **Top SHAP feature:** {s6.get('shap_top5', [{}])[0].get('feature', 'n/a')}",
                "",
                "See `phase6/economic_value.md` and `phase6/shap_feature_ranking.csv`.",
            ]
        )

    lines.extend(
        [
            "",
            "## Key findings",
            "",
            "1. **Fair day-ahead protocol** — no `demand_lag_1`; see `docs/FORECAST_TASK.md`.",
            "2. **LightGBM (571 MWh)** beats **EIA day-ahead (765 MWh)** by ~25% (DM p≈0, BH passes).",
            "3. **Ditto FL (567 MWh ± 15)** matches LightGBM; **Local MLP (558 MWh ± 12)** best overall.",
            "4. **FedAvg (~809 MWh ± 35)** underperforms local on heterogeneous BAs — personalization matters.",
            "5. **Deep baselines (appendix):** N-HiTS/Chronos did not beat LightGBM; not headline claims.",
            "6. Prior LightGBM **270 MWh** result withdrawn (1-hour peek leak).",
            "",
            "## Reproduce",
            "",
            "```powershell",
            "pip install -e \".[fl,ml,privacy]\"",
            ".\\make.ps1 build-data    # needs data/processed/eia930_featured.parquet",
            ".\\make.ps1 phase3-complete",
            ".\\make.ps1 dp-sweep",
            ".\\make.ps1 compression-sweep",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
