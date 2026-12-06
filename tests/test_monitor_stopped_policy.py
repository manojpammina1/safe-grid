"""Verify the requested stop without starting collectors or prediction jobs."""

import pytest

from safegrid.monitor.config import settings
from safegrid.research_policy import require_monitoring_authorization


def test_monitoring_stopped_in_configuration():
    assert settings()["monitoring_enabled"] is False
    with pytest.raises(PermissionError, match="stopped"):
        require_monitoring_authorization()


def test_collector_blocked_before_state_access():
    from safegrid.monitor.collector import run_once

    with pytest.raises(PermissionError, match="stopped"):
        run_once(object())


def test_forecast_blocked_before_input_access():
    from safegrid.monitor.forecast import run_forecast

    with pytest.raises(PermissionError, match="stopped"):
        run_forecast(object(), object(), object())


def test_dispatch_and_scoring_blocked():
    from safegrid.monitor.forecast import dispatch, score

    with pytest.raises(PermissionError, match="stopped"):
        dispatch(object())
    with pytest.raises(PermissionError, match="stopped"):
        score(object(), object())


def test_training_blocked_before_input_access():
    from safegrid.monitor.models import train_release

    with pytest.raises(PermissionError, match="stopped"):
        train_release(object())
