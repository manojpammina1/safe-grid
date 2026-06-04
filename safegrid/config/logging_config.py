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


def setup_logging_from_cfg(cfg: Any | None) -> None:
    """Initialize logging from a Hydra DictConfig `logging` block (optional)."""
    if cfg is None:
        setup_logging()
        return
    block = cfg.get("logging") if hasattr(cfg, "get") else None
    if block is None:
        setup_logging()
        return
    setup_logging(
        level=block.get("level"),
        log_file=block.get("file"),
        log_dir=block.get("dir"),
        run_name=block.get("run_name"),
    )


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
