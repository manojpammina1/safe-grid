"""Phase 4 sign-off: DP smoke + full epsilon sweep via subprocess per point."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

SWEEP_POINTS = [
    ("no_dp", "none"),
    ("eps_8p0", "8.0"),
    ("eps_4p0", "4.0"),
    ("eps_2p0", "2.0"),
    ("eps_1p0", "1.0"),
    ("eps_0p5", "0.5"),
]


def _run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def _merge_frontier(out_root: Path) -> None:
    partial = out_root / "frontier_partial.jsonl"
    frontier: list[dict] = []
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                frontier.append(json.loads(line))
    frontier.sort(key=lambda r: (r.get("pooled_mae") is None, r.get("pooled_mae") or 1e9))
    summary = {"frontier": frontier, "n_points": len(frontier)}
    out_path = out_root / "dp_epsilon_frontier.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({len(frontier)} points)")


def main() -> int:
    print("=== Phase 4 smoke ===")
    _run([PYTHON, str(ROOT / "scripts" / "run_dp_sweep.py"), "--config-name", "eia930_dp_fedavg_smoke"])

    out_root = ROOT / "outputs" / "eia930_dp_fedavg_sweep"
    partial = out_root / "frontier_partial.jsonl"
    if partial.exists():
        partial.unlink()

    print("\n=== Phase 4 full epsilon sweep (subprocess per point) ===")
    for label, eps in SWEEP_POINTS:
        _run(
            [
                PYTHON,
                str(ROOT / "scripts" / "run_dp_sweep_point.py"),
                "--label",
                label,
                "--epsilon",
                eps,
            ]
        )
    _merge_frontier(out_root)
    print("\nPhase 4 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
