import pytest

from safegrid.training import resources


@pytest.mark.parametrize("available_gib,expected", [(18, 4), (5, 1), (200, 24), (None, 8)])
def test_worker_default_reserves_memory_and_desktop_capacity(monkeypatch, available_gib, expected):
    monkeypatch.setattr(resources.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(
        resources,
        "available_memory_bytes",
        lambda: None if available_gib is None else available_gib * 1024**3,
    )
    assert resources.cpu_workers() == expected
