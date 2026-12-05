"""Run full 20-BA epsilon sweep (subprocess per point) and merge frontier."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
OUT_ROOT = ROOT / "outputs" / "eia930_dp_fedavg_sweep"

POINTS = [
    ("no_dp", "none"),
    ("eps_8p0", "8.0"),
    ("eps_4p0", "4.0"),
    ("eps_2p0", "2.0"),
    ("eps_1p0", "1.0"),
    ("eps_0p5", "0.5"),
]


def _merge() -> None:
    partial = OUT_ROOT / "frontier_partial.jsonl"
    frontier: list[dict] = []
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                frontier.append(json.loads(line))
    frontier.sort(
        key=lambda r: (
            r.get("target_epsilon") is None,
            -(r.get("target_epsilon") or 0.0),
        )
    )
    summary = {
        "frontier": frontier,
        "n_points": len(frontier),
        "config_note": "20-BA FedAvg 10 rounds; see docs/PHASE4_CHECKLIST.md",
    }
    path = OUT_ROOT / "dp_epsilon_frontier.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {path} ({len(frontier)} points)")


def main() -> int:
    partial = OUT_ROOT / "frontier_partial.jsonl"
    if partial.exists():
        partial.unlink()
    for label, eps in POINTS:
        cmd = [
            PYTHON,
            str(ROOT / "scripts" / "run_dp_sweep_point.py"),
            "--label",
            label,
            "--epsilon",
            eps,
        ]
        print(">>", " ".join(cmd))
        subprocess.run(cmd, cwd=ROOT, check=True)
    _merge()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
