"""Research authorization boundary: observation only until explicit approval.

This is a project execution guard, not a claim that a machine owner cannot
edit Python code. No environment-variable override is supported.
"""

from __future__ import annotations

import json
from pathlib import Path

POLICY = Path(__file__).resolve().parents[1] / "configs/monitor_v2.json"


def require_monitoring_authorization():
    """Do not restart project activity after the user's explicit stop."""
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    if policy.get("monitoring_enabled") is not True:
        raise PermissionError(
            "SAFE-GRID monitoring is stopped by the user pending professor discussion. "
            "Explicit user authorization is required before restarting."
        )


def require_simulation_authorization():
    """Fail closed before any attack/fault perturbation is constructed."""
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    if (
        policy.get("operating_mode") != "APPROVED_LOCAL_SIMULATIONS"
        or policy.get("attack_simulations_enabled") is not True
        or policy.get("professor_simulation_approval") != "GRANTED"
        or policy.get("user_authorized_simulations") is not True
    ):
        raise PermissionError(
            "Attack/fault simulations are disabled. Professor approval and subsequent "
            "explicit user authorization are required. Ordinary monitoring has a "
            "separate authorization requirement."
        )
