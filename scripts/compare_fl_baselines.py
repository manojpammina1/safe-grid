"""Build Phase 3 comparison table: Phase 2 baselines vs FL regimes."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "eia930_fl_comparison"


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pooled_mae(payload: dict, regime: str) -> float | None:
    try:
        return float(payload["results"][regime]["pooled"]["mae"])
    except (KeyError, TypeError):
        return None


def _fed_pooled(payload: dict) -> float | None:
    try:
        return float(payload["results"]["federated"]["test"]["pooled"]["mae"])
    except (KeyError, TypeError):
        return None


def _worst_ba(payload: dict) -> tuple[str | None, float | None]:
    try:
        t = payload["results"]["federated"]["test"]
        return t.get("worst_ba_id"), float(t.get("worst_ba_mae"))
    except (KeyError, TypeError):
        return None, None


def _frac_beat_local(payload: dict) -> float | None:
    try:
        return float(payload["results"]["fairness"]["frac_clients_beat_local"])
    except (KeyError, TypeError):
        return None


def _comm_bytes(payload: dict) -> int | None:
    try:
        return int(payload["results"]["federated"]["communication"]["parameter_bytes"])
    except (KeyError, TypeError):
        return payload.get("parameter_bytes")


def build_comparison(root: Path = ROOT) -> dict:
    phase2_path = root / "outputs" / "eia930_baseline_comparison" / "baseline_comparison.json"
    phase2 = _load_json(phase2_path)
    lgbm = _load_json(root / "outputs" / "eia930_lightgbm" / "metrics_seed0.json")

    rows: list[dict] = []

    if phase2:
        pooled = phase2.get("pooled_test", {})
        for name, label in [
            ("day_ahead", "EIA day-ahead"),
            ("lightgbm", "LightGBM (centralized champion)"),
            ("naive", "Seasonal naive 168h"),
            ("same_hour_yesterday", "Same-hour yesterday"),
        ]:
            if name in pooled:
                rows.append(
                    {
                        "method": label,
                        "regime": "centralized",
                        "participation": "n/a",
                        "pooled_mae_mwh": pooled[name]["mae"],
                        "source": "baseline_comparison.json",
                    }
                )
    elif lgbm:
        rows.append(
            {
                "method": "LightGBM (centralized champion)",
                "regime": "centralized",
                "participation": "n/a",
                "pooled_mae_mwh": lgbm["metrics"]["mae"],
                "source": "eia930_lightgbm/metrics_seed0.json",
            }
        )

    skip_dirs = {
        "eia930_fl_mlp_smoke",
        "eia930_fl_mlp_fedavg_multiseed",
        "eia930_fl_mlp_local_multiseed",
        "eia930_fl_mlp_ditto_multiseed",
        "eia930_fl_mlp_fedadam",
    }
    fl_dirs = sorted(
        p
        for p in (root / "outputs").glob("eia930_fl_mlp_*")
        if p.is_dir() and p.name not in skip_dirs
    )
    fedavg_full = _load_json(root / "outputs" / "eia930_fl_mlp_fedavg" / "fl_metrics.json")
    local_ms = _load_json(root / "outputs" / "eia930_fl_mlp_local_multiseed" / "fl_metrics_multiseed.json")
    if local_ms and local_ms.get("summary", {}).get("mae"):
        mae_s = local_ms["summary"]["mae"]
        rows.append(
            {
                "method": "Local MLP",
                "regime": "local",
                "participation": "20/20",
                "pooled_mae_mwh": mae_s.get("mean"),
                "pooled_mae_std": mae_s.get("std"),
                "n_seeds": mae_s.get("n_seeds"),
                "source": "eia930_fl_mlp_local_multiseed/fl_metrics_multiseed.json",
            }
        )
    elif fedavg_full:
        rows.append(
            {
                "method": "Local MLP",
                "regime": "local",
                "participation": "20/20",
                "pooled_mae_mwh": _pooled_mae(fedavg_full, "local"),
                "worst_ba_mae": None,
                "frac_beat_local": None,
                "param_bytes": _comm_bytes(fedavg_full),
                "source": "eia930_fl_mlp_fedavg",
            }
        )
    if fedavg_full:
        rows.append(
            {
                "method": "Centralized MLP",
                "regime": "centralized",
                "participation": "pooled",
                "pooled_mae_mwh": _pooled_mae(fedavg_full, "centralized"),
                "source": "eia930_fl_mlp_fedavg",
            }
        )

    ditto_ms = _load_json(root / "outputs" / "eia930_fl_mlp_ditto_multiseed" / "fl_metrics_multiseed.json")
    if ditto_ms and ditto_ms.get("summary", {}).get("mae"):
        mae_s = ditto_ms["summary"]["mae"]
        rows.append(
            {
                "method": "FL ditto (5-seed)",
                "regime": "federated",
                "participation": "20/20",
                "pooled_mae_mwh": mae_s.get("mean"),
                "pooled_mae_std": mae_s.get("std"),
                "n_seeds": mae_s.get("n_seeds"),
                "source": "eia930_fl_mlp_ditto_multiseed/fl_metrics_multiseed.json",
            }
        )

    fedavg_ms = _load_json(root / "outputs" / "eia930_fl_mlp_fedavg_multiseed" / "fl_metrics_multiseed.json")
    if fedavg_ms and fedavg_ms.get("summary", {}).get("mae"):
        mae_s = fedavg_ms["summary"]["mae"]
        rows.append(
            {
                "method": "FL fedavg (5-seed)",
                "regime": "federated",
                "participation": "20/20",
                "pooled_mae_mwh": mae_s.get("mean"),
                "pooled_mae_std": mae_s.get("std"),
                "n_seeds": mae_s.get("n_seeds"),
                "source": "eia930_fl_mlp_fedavg_multiseed/fl_metrics_multiseed.json",
            }
        )

    for path in fl_dirs:
        metrics_path = path / "fl_metrics.json"
        multiseed_path = path / "fl_metrics_multiseed.json"
        payload = _load_json(metrics_path)
        ms = _load_json(multiseed_path)

        name = path.name.replace("eia930_fl_mlp_", "")
        if name == "ditto" and ditto_ms:
            continue
        if name == "fedavg" and fedavg_ms:
            continue
        if payload and "federated" in payload.get("results", {}):
            frac_fit = payload.get("config", {}).get("fl", {}).get("fraction_fit", 1.0)
            n_clients = payload.get("n_clients", 20)
            sampled = max(1, int(round(n_clients * float(frac_fit))))
            strategy = payload.get("config", {}).get("fl", {}).get("strategy", name)
            label = f"FL {strategy}"
            if name == "fedavg_half":
                label = "FL fedavg (50% participation)"
            wid, wm = _worst_ba(payload)
            rows.append(
                {
                    "method": label,
                    "regime": "federated",
                    "participation": f"{sampled}/{n_clients}",
                    "pooled_mae_mwh": _fed_pooled(payload),
                    "worst_ba_id": wid,
                    "worst_ba_mae": wm,
                    "frac_beat_local": _frac_beat_local(payload),
                    "param_bytes": _comm_bytes(payload),
                    "fl_rounds": payload.get("config", {}).get("fl", {}).get("num_rounds"),
                    "source": path.name,
                }
            )

    # Deduplicate rows with same method/participation/source
    seen = set()
    unique_rows = []
    for r in rows:
        key = (r.get("method"), r.get("participation"), r.get("source"))
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(r)

    def _sort_key(r: dict) -> tuple:
        mae = r.get("pooled_mae_mwh")
        return (mae is None, mae if mae is not None else 1e9)

    unique_rows.sort(key=_sort_key)

    return {
        "rows": unique_rows,
        "n_fl_experiments": len(fl_dirs),
        "generated_from": str(root),
    }


def write_markdown(table: dict, path: Path) -> None:
    lines = [
        "# EIA-930 forecast comparison (Phase 2 baselines vs Phase 3 FL)",
        "",
        "| Method | Participation | Pooled MAE (MWh) | Worst BA MAE | frac beat local |",
        "|--------|---------------|------------------|--------------|-----------------|",
    ]
    for r in table["rows"]:
        mae = r.get("pooled_mae_mwh")
        if mae is None:
            mae_str = "—"
        elif r.get("pooled_mae_std") is not None:
            mae_str = f"{mae:.1f} ± {r['pooled_mae_std']:.1f}"
        else:
            mae_str = f"{mae:.1f}"
        worst = r.get("worst_ba_mae")
        worst_str = f"{worst:.0f}" if worst is not None else "—"
        frac = r.get("frac_beat_local")
        frac_str = f"{frac:.0%}" if frac is not None else "—"
        method = r.get("method", "?")
        part = r.get("participation", "—")
        lines.append(f"| {method} | {part} | {mae_str} | {worst_str} | {frac_str} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    table = build_comparison()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "fl_comparison_table.json"
    md_path = OUT_DIR / "fl_comparison_table.md"
    json_path.write_text(json.dumps(table, indent=2), encoding="utf-8")
    write_markdown(table, md_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    for r in table["rows"]:
        mae = r.get("pooled_mae_mwh")
        print(f"  {r.get('method')}: MAE={mae:.1f}" if mae else f"  {r.get('method')}: —")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
