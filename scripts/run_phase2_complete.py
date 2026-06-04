"""Run full Phase 2 pipeline: eval, rolling CV, optional NHITS smoke."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def _run(cmd: list[str], root: Path, log_name: str) -> int:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log = root / "logs" / f"{log_name}_{stamp}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {' '.join(cmd)} ===", flush=True)
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    log.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    print(proc.stdout[-2000:] if len(proc.stdout) > 2000 else proc.stdout, flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-1000:], flush=True)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 complete pipeline")
    parser.add_argument("--skip-rolling-cv", action="store_true")
    parser.add_argument("--skip-nhits", action="store_true")
    parser.add_argument("--skip-multiseed", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    py = sys.executable
    env = os.environ.copy()
    env["WANDB_MODE"] = "disabled"
    env["LOG_TO_FILE"] = "1"

    steps: list[tuple[str, list[str]]] = [
        ("check_cuda", [py, "scripts/check_cuda.py"]),
    ]
    if not args.skip_multiseed:
        steps.append(
            ("lightgbm_multiseed", [py, "scripts/run_experiment.py", "--config-name", "eia930_lightgbm_multiseed"])
        )
    steps.append(("phase2_eval", [py, "scripts/run_phase2_eval.py"]))
    if not args.skip_rolling_cv:
        steps.append(("rolling_cv", [py, "scripts/run_rolling_cv.py"]))
    if not args.skip_nhits:
        steps.append(("nhits_smoke", [py, "scripts/run_experiment.py", "--config-name", "eia930_nhits_smoke"]))

    master = root / "logs" / f"phase2_complete_{time.strftime('%Y%m%d_%H%M%S')}.log"
    failed = []
    for name, cmd in steps:
        rc = _run(cmd, root, f"phase2_{name}")
        with master.open("a", encoding="utf-8") as f:
            f.write(f"{name}: exit {rc}\n")
        if rc != 0:
            failed.append(name)
            if name in ("nhits_smoke",):
                print(f"WARN: {name} failed (optional GPU stack)", flush=True)
            else:
                print(f"FAIL: {name}", flush=True)

    print(f"\nMaster log: {master}")
    if any(f for f in failed if f != "nhits_smoke"):
        return 1
    print("Phase 2 complete pipeline finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
