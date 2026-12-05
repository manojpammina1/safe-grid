"""Verify PyTorch CUDA in this project's virtual environment."""

from __future__ import annotations

import sys

from safegrid.config.logging_config import setup_logging, get_logger
from safegrid.config.run_manifest import collect_system_info

logger = get_logger("scripts.check_cuda")


def main() -> int:
    setup_logging(run_name="check_cuda")
    info = collect_system_info()
    print(f"Python: {sys.version.split()[0]}")
    print(f"CPUs: {info.cpu_count}")
    if info.ram_gb:
        print(f"RAM: {info.ram_gb} GB")

    try:
        import torch
    except ImportError:
        print("PyTorch: NOT INSTALLED in .venv")
        print("Install: pip install torch --index-url https://download.pytorch.org/whl/cu124")
        return 1

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA built: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("GPU: not usable (driver mismatch or CPU-only torch wheel)")
        return 1

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    mem_gb = props.total_memory / (1024**3)
    print(f"GPU 0: {name} ({mem_gb:.1f} GB)")
    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x.T
    torch.cuda.synchronize()
    print(f"CUDA matmul OK: {tuple(y.shape)} on {y.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
