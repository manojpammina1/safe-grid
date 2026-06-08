"""Logging progress / ETA helpers."""

from safegrid.config.logging_config import format_duration


def test_format_duration():
    assert format_duration(45) == "45s"
    assert format_duration(90) == "1.5m"
    assert format_duration(3661) == "1h01m"
