"""Load secrets and runtime settings from environment / .env file."""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: Path | str | None = None) -> bool:
    """Load key=value pairs from .env if present. Returns True if file was loaded."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / ".env"
    else:
        path = Path(path)

    if not path.is_file():
        return False

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ[key] = value
    return True


def get_env(key: str, default: str | None = None, required: bool = False) -> str | None:
    """Read an environment variable, optionally raising if missing."""
    load_dotenv()
    value = os.environ.get(key, default)
    if required and not value:
        raise EnvironmentError(f"Missing required environment variable: {key}")
    return value


def wandb_settings() -> dict[str, str | None]:
    """Return W&B settings from environment."""
    load_dotenv()
    return {
        "api_key": os.environ.get("WANDB_API_KEY"),
        "entity": os.environ.get("WANDB_ENTITY"),
        "project": os.environ.get("WANDB_PROJECT", "safegrid-research"),
        "mode": os.environ.get("WANDB_MODE", "offline"),
    }


def wandb_settings_safe() -> dict[str, str | None]:
    """W&B settings with API key masked for logging."""
    s = wandb_settings()
    key = s.get("api_key")
    if key:
        s["api_key"] = key[:4] + "..." + key[-4:] if len(key) > 8 else "***"
    else:
        s["api_key"] = "(not set)"
    return s
