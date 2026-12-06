"""Passive checks only: never construct or run simulated attack inputs."""

from __future__ import annotations

import ast
import json

import pytest

from safegrid.monitor.config import ROOT, settings
from safegrid.monitor.replay import temperature_attack
from safegrid.research_policy import require_simulation_authorization


def test_current_policy_is_passive_only():
    policy = settings()
    assert policy["operating_mode"] == "PASSIVE_ONLY"
    assert policy["attack_simulations_enabled"] is False
    assert policy["professor_simulation_approval"] == "NOT_GRANTED"
    assert policy["user_authorized_simulations"] is False


def test_simulation_blocked_without_accessing_inputs():
    with pytest.raises(PermissionError, match="disabled"):
        temperature_attack(object(), object(), "persistent_neg2")


@pytest.mark.parametrize(
    "policy",
    [
        {},
        {"attack_simulations_enabled": True},
        {"operating_mode": "PASSIVE_ONLY", "professor_simulation_approval": "GRANTED"},
    ],
)
def test_partial_or_missing_authorization_fails_closed(tmp_path, monkeypatch, policy):
    import safegrid.research_policy as research_policy

    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    monkeypatch.setattr(research_policy, "POLICY", path)
    with pytest.raises(PermissionError):
        require_simulation_authorization()


def test_legacy_experiment_guards_precede_execution():
    entries = {
        "scripts/dissertation_pre_meeting.py": ["main", "pilot_modules"],
        "scripts/dissertation_direct_quantiles.py": ["main", "fit_one"],
        "scripts/dissertation_calibration_controls.py": ["main"],
        "scripts/dissertation_ood_controls.py": ["main"],
        "scripts/dissertation_newer_run_control.py": ["main"],
        "scripts/dissertation_gpu_controls.py": ["main", "replay_primary"],
        "scripts/dissertation_selector_stability.py": ["main"],
        "scripts/dissertation_simple_selector.py": ["main"],
        "scripts/refine_dissertation_scheduling.py": ["main"],
        "safegrid/pilot/dissertation_controls.py": ["policies", "run_phase"],
        "safegrid/pilot/scheduling_control.py": ["run_scheduling"],
    }
    for path, names in entries.items():
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        found = 0
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                body = node.body
                if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                    body = body[1:]
                assert isinstance(body[0], ast.ImportFrom)
                assert body[0].module == "safegrid.research_policy"
                assert isinstance(body[1], ast.Expr) and isinstance(body[1].value, ast.Call)
                assert body[1].value.func.id == "require_simulation_authorization"
                found += 1
        assert found == len(names)


def test_dashboard_has_no_simulation_or_replay_controls(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import safegrid.monitor.config as config

    monkeypatch.setattr(config, "STATE", tmp_path)
    app = AppTest.from_file(str(ROOT / "safegrid/monitor/app.py")).run(timeout=30)
    assert not app.exception
    if settings().get("monitoring_enabled", False):
        assert "5 · Passive-only policy" in [t.label for t in app.tabs]
    else:
        assert not app.tabs
        assert any("stopped" in info.value for info in app.info)
    assert not app.button
    assert not app.checkbox
    assert "Simulated fault" not in [s.label for s in app.selectbox]


def test_background_jobs_are_only_collection_and_forecast_dispatch():
    script = (ROOT / "scripts/setup_monitor_v2_scheduler.ps1").read_text()
    assert "Command='collect'" in script and "Command='dispatch'" in script
    assert not any(
        word in script.lower() for word in ("temperature_attack", "gate_zero", "dissertation_")
    )
