"""Build Phase 5 communication–accuracy comparison table."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "eia930_fl_compression_comparison"


def build_table(root: Path = ROOT) -> dict:
    frontier_path = root / "outputs" / "eia930_fl_compression_sweep" / "compression_frontier.json"
    rows: list[dict] = []

    if frontier_path.exists():
        data = json.loads(frontier_path.read_text(encoding="utf-8"))
        for pt in data.get("frontier", []):
            rows.append(
                {
                    "method": pt.get("spec", pt.get("label")),
                    "pooled_mae_mwh": pt.get("pooled_mae"),
                    "bytes_up_per_round": pt.get("bytes_up_per_round"),
                    "comm_savings_pct": pt.get("comm_savings_pct"),
                    "source": "compression_frontier.json",
                }
            )
    else:
        partial = root / "outputs" / "eia930_fl_compression_sweep" / "frontier_partial.jsonl"
        if partial.exists():
            for line in partial.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    pt = json.loads(line)
                    rows.append(
                        {
                            "method": pt.get("spec", pt.get("label")),
                            "pooled_mae_mwh": pt.get("pooled_mae"),
                            "bytes_up_per_round": pt.get("bytes_up_per_round"),
                            "comm_savings_pct": pt.get("comm_savings_pct"),
                            "source": "frontier_partial.jsonl",
                        }
                    )

    fedavg = root / "outputs" / "eia930_fl_mlp_fedavg" / "fl_metrics.json"
    if fedavg.exists():
        payload = json.loads(fedavg.read_text(encoding="utf-8"))
        try:
            mae = payload["results"]["federated"]["test"]["pooled"]["mae"]
            comm = payload["results"]["federated"]["communication"]
            rows.insert(
                0,
                {
                    "method": "dense_fedavg_phase3",
                    "pooled_mae_mwh": mae,
                    "bytes_up_per_round": comm.get("bytes_up_per_round"),
                    "comm_savings_pct": 0.0,
                    "source": "eia930_fl_mlp_fedavg",
                },
            )
        except (KeyError, TypeError):
            pass

    rows.sort(key=lambda r: -(r.get("comm_savings_pct") or 0))
    return {"rows": rows, "n_methods": len(rows)}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = build_table()
    json_path = OUT_DIR / "compression_comparison.json"
    json_path.write_text(json.dumps(table, indent=2), encoding="utf-8")

    lines = [
        "# FL communication compression comparison",
        "",
        "| Method | Pooled MAE (MWh) | Upload bytes/round | Comm savings % |",
        "|--------|------------------|--------------------|----------------|",
    ]
    for row in table["rows"]:
        mae = row.get("pooled_mae_mwh")
        mae_s = f"{mae:.1f}" if mae is not None else "n/a"
        up = row.get("bytes_up_per_round")
        up_s = f"{up:,}" if up is not None else "n/a"
        sav = row.get("comm_savings_pct", 0)
        lines.append(f"| {row['method']} | {mae_s} | {up_s} | {sav:.1f} |")

    md_path = OUT_DIR / "compression_comparison.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
