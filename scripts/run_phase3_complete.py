"""Run full Phase 3 sign-off: strategies, half participation, multiseed, comparison."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

# Order: federated-only runs first (fast), then multiseed, then comparison.
RUNS: list[tuple[str, list[str]]] = [
    ("fedprox", ["--config-name", "eia930_fl_mlp_fedprox"]),
    ("fedadam", ["--config-name", "eia930_fl_mlp_fedadam"]),
    ("ditto", ["--config-name", "eia930_fl_mlp_ditto"]),
    ("fedavg_half", ["--config-name", "eia930_fl_mlp_fedavg_half"]),
    ("fedavg_multiseed", ["--config-name", "eia930_fl_mlp_fedavg_multiseed"]),
]


def _run_fl(args: list[str]) -> None:
    cmd = [PYTHON, str(ROOT / "scripts" / "run_fl.py"), *args]
    print(">>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def _run_multiseed() -> None:
    cmd = [PYTHON, str(ROOT / "scripts" / "run_fl_multiseed.py")]
    print(">>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> int:
    fedavg_metrics = ROOT / "outputs" / "eia930_fl_mlp_fedavg" / "fl_metrics.json"
    if not fedavg_metrics.exists():
        print("Running full FedAvg (local + centralized + federated)...")
        _run_fl(["--config-name", "eia930_fl_mlp_fedavg"])
    else:
        print(f"Skip FedAvg full run (exists): {fedavg_metrics}")

    for label, args in RUNS:
        if label == "fedavg_multiseed":
            _run_multiseed()
            continue
        print(f"\n=== {label} ===")
        _run_fl(args)

    print("\n=== comparison table ===")
    cmp_script = ROOT / "scripts" / "compare_fl_baselines.py"
    subprocess.run([PYTHON, str(cmp_script)], cwd=ROOT, check=True)
    print("\nPhase 3 complete. See outputs/eia930_fl_comparison/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
