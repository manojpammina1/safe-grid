"""Central logging configuration for Safe-Grid flows."""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_CONFIGURED = False

DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str | None = None,
    log_file: str | Path | None = None,
    log_dir: str | Path | None = None,
    run_name: str | None = None,
) -> None:
    """Configure console (+ optional file) logging for the safegrid package tree.

    Environment overrides:
      LOG_LEVEL   — DEBUG, INFO, WARNING, ERROR (default INFO)
      LOG_FILE    — explicit log file path
      LOG_DIR     — directory for auto-named logs (default logs/)
      LOG_TO_FILE — if 1/true/yes, write to LOG_DIR/<run_name>.log
      RUN_NAME    — suffix for auto log file
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    level_name = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, level_name, logging.INFO)

    log_dir_path = Path(log_dir or os.environ.get("LOG_DIR", "logs"))
    run_name = run_name or os.environ.get("RUN_NAME", "safegrid")

    log_file_path: Path | None = None
    explicit_file = log_file or os.environ.get("LOG_FILE")
    if explicit_file:
        log_file_path = Path(explicit_file)
    elif os.environ.get("LOG_TO_FILE", "").lower() in ("1", "true", "yes"):
        log_dir_path.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        log_file_path = log_dir_path / f"{run_name}_{stamp}.log"

    formatter = logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATE)

    root = logging.getLogger("safegrid")
    root.setLevel(log_level)
    root.propagate = False

    if not root.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        root.addHandler(console)

        if log_file_path:
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
            root.info("Logging to file: %s", log_file_path)

    # Keep third-party noise down unless DEBUG
    if log_level > logging.DEBUG:
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("requests").setLevel(logging.WARNING)

    _CONFIGURED = True
    root.info("Safe-Grid logging initialized (level=%s)", level_name)


def setup_logging_from_cfg(cfg: Any | None) -> str | None:
    """Initialize logging from a Hydra DictConfig `logging` block (optional).

    Returns path to log file if file logging is enabled, else None.
    """
    if cfg is None:
        setup_logging()
        return _active_log_file()

    block = cfg.get("logging") if hasattr(cfg, "get") else None
    if block is None:
        setup_logging()
        return _active_log_file()

    to_file = block.get("to_file", False)
    if str(os.environ.get("LOG_TO_FILE", "")).lower() in ("1", "true", "yes"):
        to_file = True

    log_file = block.get("file")
    if to_file and not log_file:
        log_dir = Path(block.get("dir") or os.environ.get("LOG_DIR", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        run_name = block.get("run_name") or "safegrid"
        log_file = str(log_dir / f"{run_name}_{stamp}.log")

    setup_logging(
        level=block.get("level"),
        log_file=log_file,
        log_dir=block.get("dir"),
        run_name=block.get("run_name"),
    )
    return _active_log_file()


def _active_log_file() -> str | None:
    root = logging.getLogger("safegrid")
    for h in root.handlers:
        if isinstance(h, logging.FileHandler):
            return h.baseFilename
    return None


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the safegrid namespace."""
    if name.startswith("safegrid."):
        return logging.getLogger(name)
    return logging.getLogger(f"safegrid.{name}")


@contextmanager
def log_step(logger: logging.Logger, step: str, **context: Any) -> Iterator[None]:
    """Log START/DONE/FAIL for a pipeline step with elapsed time."""
    ctx = " | ".join(f"{k}={v}" for k, v in context.items()) if context else ""
    label = f"{step} ({ctx})" if ctx else step
    logger.info("START %s", label)
    t0 = time.perf_counter()
    try:
        yield
        logger.info("DONE  %s (%.2fs)", label, time.perf_counter() - t0)
    except Exception:
        logger.exception("FAIL  %s (%.2fs)", label, time.perf_counter() - t0)
        raise


def log_progress(
    logger: logging.Logger,
    current: int,
    total: int,
    message: str,
    *,
    every: int = 1,
) -> None:
    """Log progress as [current/total] message (throttled by `every`)."""
    if total <= 0:
        return
    if current == 1 or current == total or current % every == 0:
        pct = 100.0 * current / total
        logger.info("[%s/%s] (%.0f%%) %s", current, total, pct, message)


def format_duration(seconds: float) -> str:
    """Human-readable duration for log ETA lines."""
    if seconds < 0:
        return "0s"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours}h{minutes:02d}m"


def log_progress_eta(
    logger: logging.Logger,
    current: int,
    total: int,
    message: str,
    *,
    elapsed_sec: float,
    extra: str = "",
) -> None:
    """Log [current/total] with elapsed time and ETA for remaining steps."""
    if total <= 0:
        return
    pct = 100.0 * current / total
    avg = elapsed_sec / current if current > 0 else 0.0
    eta_sec = avg * (total - current)
    suffix = f" | {extra}" if extra else ""
    logger.info(
        "[%s/%s] (%.0f%%) %s | elapsed=%s eta=%s%s",
        current,
        total,
        pct,
        message,
        format_duration(elapsed_sec),
        format_duration(eta_sec),
        suffix,
    )
