"""Tests for centralized logging setup."""

from __future__ import annotations

import logging

import pytest

import safegrid.config.logging_config as lc


@pytest.fixture(autouse=True)
def reset_logging_state():
    lc._CONFIGURED = False
    root = logging.getLogger("safegrid")
    root.handlers.clear()
    yield
    lc._CONFIGURED = False
    root.handlers.clear()


def test_setup_logging_creates_safegrid_logger():
    lc.setup_logging(level="INFO", run_name="test")
    logger = lc.get_logger("test.module")
    assert logger.name == "safegrid.test.module"


def test_log_step_success(capsys):
    lc.setup_logging(level="INFO", run_name="test")
    logger = lc.get_logger("test")
    with lc.log_step(logger, "demo_step", n=1):
        pass
    out = capsys.readouterr().out
    assert "START demo_step" in out
    assert "DONE  demo_step" in out


def test_log_progress(capsys):
    lc.setup_logging(level="INFO", run_name="test")
    logger = lc.get_logger("test")
    lc.log_progress(logger, 2, 4, "halfway")
    out = capsys.readouterr().out
    assert "[2/4]" in out
