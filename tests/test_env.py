import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from safegrid.config import env as env_module
from safegrid.config.env import get_env, load_dotenv, wandb_settings


@contextmanager
def _temp_env_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False) as f:
        f.write("EIA_API_KEY=test-key-123\n")
        path = Path(f.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def test_load_dotenv_from_temp_file():
    with _temp_env_file() as env_path:
        os.environ.pop("EIA_API_KEY", None)
        loaded = load_dotenv(env_path)
        assert loaded is True
        # Read directly; get_env() would reload the project .env and overwrite this.
        assert os.environ.get("EIA_API_KEY") == "test-key-123"


def test_wandb_settings_defaults(monkeypatch):
    example = Path(__file__).resolve().parents[1] / ".env.example"
    monkeypatch.setattr(env_module, "load_dotenv", lambda path=None: load_dotenv(example))
    settings = wandb_settings()
    assert settings["project"] == "safegrid-research"
    assert settings["entity"] == ""


def test_get_env_required_raises():
    os.environ.pop("NONEXISTENT_SAFEGRID_KEY", None)
    with pytest.raises(EnvironmentError):
        get_env("NONEXISTENT_SAFEGRID_KEY", required=True)
