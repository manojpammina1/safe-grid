"""Experiment tracking (Weights & Biases with offline fallback)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from safegrid.config.env import load_dotenv, wandb_settings


@contextmanager
def wandb_run(
    project: str | None = None,
    name: str | None = None,
    config: dict[str, Any] | None = None,
    enabled: bool | None = None,
    entity: str | None = None,
) -> Iterator[Any]:
    """Context manager for W&B runs. Falls back to no-op if disabled or unavailable."""
    load_dotenv()
    settings = wandb_settings()

    if enabled is None:
        enabled = settings["mode"] != "disabled"

    if not enabled:
        yield _NoOpRun(config or {})
        return

    try:
        import wandb
    except ImportError:
        yield _NoOpRun(config or {})
        return

    project = project or settings["project"] or "safegrid-research"
    entity = entity or settings["entity"]
    mode = settings["mode"] or "offline"

    init_kwargs: dict[str, Any] = {
        "project": project,
        "name": name,
        "config": config,
        "mode": mode,
        "reinit": True,
    }
    if entity:
        init_kwargs["entity"] = entity

    run = wandb.init(**init_kwargs)
    try:
        yield run
    finally:
        run.finish()


class _NoOpRun:
    def __init__(self, config: dict[str, Any]):
        self.config = config

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        pass

    def summary(self) -> dict[str, Any]:
        return {}
