"""Phase 7 — results tables from curated `results/` bundle."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def _load_json(rel: str) -> dict | list | None:
    path = RESULTS / rel
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def multiseed_mae_std(data: dict | None) -> tuple[float | None, float | None]:
    """Read pooled MAE from multiseed JSON (either `results` or `summary.mae`)."""
    if not data:
        return None, None
    r = data.get("results", {})
    if r.get("pooled_mae_mean") is not None:
        return r.get("pooled_mae_mean"), r.get("pooled_mae_std")
    s = data.get("summary", {}).get("mae", {})
    return s.get("mean"), s.get("std")


def main_results_table_md() -> str:
    """Headline MAE comparison (Phase 2–3 + EIA baseline)."""
    rows: list[tuple[str, str, str]] = []

    local = _load_json("phase3/fl_metrics_local_multiseed.json")
    mae, std = multiseed_mae_std(local if isinstance(local, dict) else None)
    if mae is not None:
        label = f"{mae:.1f} ± {std:.1f}" if std is not None else f"{mae:.1f}"
        rows.append(("Local MLP (5-seed)", "20/20", label))

    ditto = _load_json("phase3/fl_metrics_ditto_multiseed.json")
    mae, std = multiseed_mae_std(ditto if isinstance(ditto, dict) else None)
    if mae is not None:
        label = f"{mae:.1f} ± {std:.1f}" if std is not None else f"{mae:.1f}"
        rows.append(("Ditto FL (5-seed)", "20/20", label))

    lgbm = _load_json("phase2/lightgbm_metrics_seed0.json")
    if lgbm:
        mae = lgbm.get("metrics", {}).get("mae") or lgbm.get("metrics", {}).get("pooled", {}).get("mae")
        if mae is not None:
            rows.append(("LightGBM (centralized)", "n/a", f"{mae:.1f}"))

    baseline = _load_json("phase2/baseline_comparison.json")
    if baseline:
        da = baseline.get("pooled_test", {}).get("day_ahead", {})
        if da.get("mae") is not None:
            rows.append(("EIA day-ahead", "n/a", f"{da['mae']:.1f}"))

    fedavg = _load_json("phase3/fl_metrics_multiseed.json")
    mae, std = multiseed_mae_std(fedavg if isinstance(fedavg, dict) else None)
    if mae is not None:
        label = f"{mae:.1f} ± {std:.1f}" if std is not None else f"{mae:.1f}"
        rows.append(("FedAvg FL (5-seed)", "20/20", label))

    lines = [
        "# Main results — pooled test MAE (MWh)",
        "",
        "Fair day-ahead protocol (h=24); 20 balancing authorities; 2024 holdout.",
        "",
        "| Method | Participation | Pooled MAE (MWh) |",
        "|--------|---------------|------------------:|",
    ]
    for method, part, mae in rows:
        lines.append(f"| {method} | {part} | {mae} |")
    lines.append("")
    return "\n".join(lines)


def appendix_deep_baselines_md() -> str:
    lines = [
        "# Appendix — deep baselines (not headline)",
        "",
        "| Model | Pooled test MAE (MWh) |",
        "|-------|----------------------:|",
    ]
    nhits = _load_json("phase2/nhits_metrics_multiseed.json")
    if nhits and isinstance(nhits, dict):
        s = nhits.get("summary", {}).get("mae", {})
        m, sd = s.get("mean"), s.get("std")
        if m is not None:
            cell = f"{m:.1f} ± {sd:.1f}" if sd is not None else f"{m:.1f}"
            lines.append(f"| N-HiTS (5-seed) | {cell} |")
    chronos = _load_json("phase2/chronos_metrics_seed0.json")
    if chronos:
        m = chronos.get("metrics", {}).get("mae") or chronos.get("pooled_mae")
        if m is not None:
            lines.append(f"| Chronos zero-shot | {m:.1f} |")
    lines.append("")
    return "\n".join(lines)


def dp_frontier_md() -> str:
    data = _load_json("phase4/dp_epsilon_frontier.json")
    if not data:
        return "# DP-FedAvg ε frontier\n\n(no artifact)\n"
    lines = [
        "# DP-FedAvg ε frontier",
        "",
        "Client-level DP on FedResidualMLP; fair day-ahead task.",
        "",
        "| ε | Pooled MAE (MWh) |",
        "|---|-----------------:|",
    ]
    for pt in data.get("frontier", []):
        eps = pt.get("target_epsilon")
        mae = pt.get("pooled_mae")
        if eps is None or mae is None:
            continue
        label = "∞ (no DP)" if eps == float("inf") else f"{eps:g}"
        lines.append(f"| {label} | {mae:,.0f} |")
    lines.append("")
    return "\n".join(lines)


def compression_table_md() -> str:
    path = RESULTS / "phase5/compression_comparison.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return "# Compression comparison\n\n(no artifact)\n"


def write_all_tables(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("table_main_results.md", main_results_table_md()),
        ("table_appendix_deep.md", appendix_deep_baselines_md()),
        ("table_dp_frontier.md", dp_frontier_md()),
        ("table_compression.md", compression_table_md()),
    ]
    written: list[Path] = []
    for name, text in specs:
        p = out_dir / name
        p.write_text(text, encoding="utf-8")
        written.append(p)
    return written
