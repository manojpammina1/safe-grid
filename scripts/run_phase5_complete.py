"""Phase 5 sign-off: compression smoke + full method sweep."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> int:
    print("=== Phase 5 smoke ===")
    _run(
        [
            PYTHON,
            str(ROOT / "scripts" / "run_compression_sweep.py"),
            "--config-name",
            "eia930_fl_compression_smoke",
        ]
    )

    print("\n=== Phase 5 full compression sweep ===")
    _run([PYTHON, str(ROOT / "scripts" / "run_compression_sweep_all.py")])

    print("\n=== Comparison table ===")
    _run([PYTHON, str(ROOT / "scripts" / "compare_compression.py")])

    print("\nPhase 5 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
