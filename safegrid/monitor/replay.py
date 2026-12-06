"""Shadow transformations only: no collector or ledger writes."""

from __future__ import annotations

import numpy as np


def temperature_attack(values_f, local_hours, scenario, cached=False):
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    values = np.asarray(values_f, dtype=float).copy()
    peak = (np.asarray(local_hours) >= 12) & (np.asarray(local_hours) <= 20)
    if scenario == "persistent_neg2" or (scenario == "fresh_neg2" and not cached):
        values[peak] -= 3.6
    return values


def disagreement(first, second, expected):
    """One version per producer; unique common instants, never a Cartesian join."""
    a, b = dict(first), dict(second)
    common = sorted(set(a) & set(b))
    if not common:
        return {
            "status": "Unknown",
            "matched_hours": 0,
            "expected_hours": expected,
            "over_2c_hours": None,
        }
    differences = [abs(a[t] - b[t]) / 1.8 for t in common]
    return dict(
        status="Complete" if len(common) == expected else "Partial",
        matched_hours=len(common),
        expected_hours=expected,
        over_2c_hours=int(sum(v > 2 for v in differences)),
        max_absolute_c=float(max(differences)),
    )
