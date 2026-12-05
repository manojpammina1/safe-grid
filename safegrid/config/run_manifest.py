"""Run manifest: system info, timings, and effort log for experiments."""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from safegrid.config.logging_config import get_logger

logger = get_logger("config.run_manifest")


@dataclass
class SystemInfo:
    hostname: str = ""
    platform: str = ""
    python: str = ""
    cpu_count: int = 0
    ram_gb: float | None = None
    gpu_available: bool = False
    gpu_name: str | None = None
    cuda_version: str | None = None
    torch_version: str | None = None


@dataclass
class RunManifest:
    experiment_name: str = ""
    model: str = ""
    config_name: str = ""
    started_at: str = ""
    finished_at: str = ""
    elapsed_sec: float = 0.0
    status: str = "running"
    log_file: str | None = None
    output_dir: str = ""
    system: SystemInfo = field(default_factory=SystemInfo)
    data: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def add_step(self, name: str, elapsed_sec: float, **extra: Any) -> None:
        self.steps.append({"name": name, "elapsed_sec": round(elapsed_sec, 3), **extra})

    def finish(self, status: str = "ok") -> None:
        self.status = status
        self.finished_at = datetime.now(timezone.utc).isoformat()


def collect_system_info() -> SystemInfo:
    info = SystemInfo(
        hostname=platform.node(),
        platform=platform.platform(),
        python=platform.python_version(),
        cpu_count=os.cpu_count() or 0,
    )
    try:
        import psutil

        info.ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    except ImportError:
        pass

    try:
        import torch

        info.torch_version = torch.__version__
        info.gpu_available = torch.cuda.is_available()
        if info.gpu_available:
            info.gpu_name = torch.cuda.get_device_name(0)
            info.cuda_version = torch.version.cuda
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("GPU probe failed: %s", exc)

    return info


def write_manifest(manifest: RunManifest, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "run_manifest.json"
    payload = asdict(manifest)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote run manifest: %s", path)
    return path


@dataclass
class ManifestRecorder:
    """Context manager to record wall time and write manifest on exit."""

    manifest: RunManifest
    out_dir: Path
    _t0: float = field(default=0.0, repr=False)

    def __enter__(self) -> RunManifest:
        self._t0 = time.perf_counter()
        self.manifest.started_at = datetime.now(timezone.utc).isoformat()
        self.manifest.system = collect_system_info()
        logger.info(
            "Run manifest: experiment=%s model=%s cpu=%s gpu=%s (%s)",
            self.manifest.experiment_name,
            self.manifest.model,
            self.manifest.system.cpu_count,
            self.manifest.system.gpu_available,
            self.manifest.system.gpu_name or "n/a",
        )
        return self.manifest

    def __exit__(self, exc_type, exc, tb) -> None:
        self.manifest.elapsed_sec = round(time.perf_counter() - self._t0, 3)
        if exc is not None:
            self.manifest.finish(status="failed")
            self.manifest.notes.append(f"{exc_type.__name__}: {exc}")
        else:
            self.manifest.finish(status="ok")
        write_manifest(self.manifest, self.out_dir)
