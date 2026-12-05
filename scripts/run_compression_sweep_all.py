"""Run full 20-BA compression sweep (subprocess per method)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
OUT_ROOT = ROOT / "outputs" / "eia930_fl_compression_sweep"

METHODS = [
    "none",
    "magnitude:0.1",
    "magnitude:0.5",
    "topk:0.1",
    "topk:0.25",
    "quantize:8",
]


def _merge() -> None:
    partial = OUT_ROOT / "frontier_partial.jsonl"
    frontier: list[dict] = []
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                frontier.append(json.loads(line))
    frontier.sort(key=lambda r: -(r.get("comm_savings_pct") or 0))
    summary = {
        "frontier": frontier,
        "n_points": len(frontier),
        "config_note": "20-BA FedAvg 10 rounds; see docs/PHASE5_CHECKLIST.md",
    }
    path = OUT_ROOT / "compression_frontier.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {path} ({len(frontier)} points)")


def main() -> int:
    partial = OUT_ROOT / "frontier_partial.jsonl"
    if partial.exists():
        partial.unlink()
    for method in METHODS:
        cmd = [
            PYTHON,
            str(ROOT / "scripts" / "run_compression_point.py"),
            "--method",
            method,
        ]
        print(">>", " ".join(cmd))
        subprocess.run(cmd, cwd=ROOT, check=True)
    _merge()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
