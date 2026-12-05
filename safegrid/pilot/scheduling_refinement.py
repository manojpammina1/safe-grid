"""Improve numerical precision without selecting schedules using actual outcomes."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

from safegrid.pilot import scheduling_control as sc

_BANK = []
_REFERENCE = {}


def binary_values(model):
    import pyomo.environ as pyo

    return {
        key: {
            g: [round(pyo.value(getattr(model, key)[g, t])) for t in range(1, 25)]
            for g in sc._STATE["case"]["thermal_generators"]
        }
        for key in ["ug", "vg", "wg"]
    }


def initialize(source, cfg, bank_folder=None):
    sc.initialize(source, cfg)
    global _BANK, _REFERENCE
    _REFERENCE = copy.deepcopy(sc._STATE["mip_start"])
    _BANK = []
    if bank_folder:
        for path in sorted(Path(bank_folder).glob("scale_*.json")):
            record = json.loads(path.read_text())
            if record.get("planned", {}).get("has_solution"):
                _BANK.append(record)


def bank_job(scale):
    forecast = np.asarray(sc._STATE["case"]["demand"][:24]) * scale
    model = sc.build_model(forecast)
    result = sc.solve_model(model)
    record = {
        "scale": scale,
        "forecast_mean_mw": float(forecast.mean()),
        "planned": result,
        "input_scope": "pinned benchmark demand only, not evaluation actuals",
    }
    if result["has_solution"]:
        record["commitment"] = binary_values(model)
    return record


def select_planning_incumbent(old, new):
    """Combine proofs for identical problems; realized cost never selects a plan."""
    if not new["planned"]["has_solution"] or not new.get("realized", {}).get("has_solution"):
        return copy.deepcopy(old)
    chosen = new if new["planned"]["objective"] < old["planned"]["objective"] else old
    result = copy.deepcopy(chosen)
    strongest = max(old["planned"]["lower_bound"], new["planned"]["lower_bound"])
    upper = result["planned"]["objective"]
    if strongest > upper + max(1e-5, abs(upper) * 1e-7):
        raise ValueError("Inconsistent bounds for the same planning problem")
    result["planned"]["lower_bound"] = strongest
    result["planned"]["gap_fraction"] = max(0.0, (upper - strongest) / max(abs(upper), 1.0))
    result["selection_rule"] = (
        "minimum planning objective, maximum valid lower bound; no actual-outcome selection"
    )
    result["selected_new_attempt"] = chosen is new
    return result


def refine_job(job):
    import pyomo.environ as pyo

    start = time.time()
    forecast = np.asarray(job["forecast"])
    actual = np.asarray(job["actual"])
    previous = job["old"]
    initialization = "fixed benchmark-only reference"
    if previous.get("commitment"):
        sc._STATE["mip_start"] = previous["commitment"]
        initialization = "previous feasible planning incumbent"
    elif _BANK:
        closest = min(_BANK, key=lambda r: abs(r["forecast_mean_mw"] - forecast.mean()))
        sc._STATE["mip_start"] = closest["commitment"]
        initialization = f"benchmark-only bank scale {closest['scale']}"
    else:
        sc._STATE["mip_start"] = copy.deepcopy(_REFERENCE)
    model = sc.build_model(forecast)
    planned = sc.solve_model(model)
    result = {"key": job["key"], "planned": planned, "initialization": initialization}
    if planned["has_solution"]:
        result["commitment"] = binary_values(model)
        error = 0.0
        for component in [model.ug, model.vg, model.wg, model.dg]:
            for variable in component.values():
                value = pyo.value(variable)
                error = max(error, abs(value - round(value)))
                variable.fix(round(value))
        for t, value in enumerate(actual, 1):
            model.demand[t].set_value(model.demand[t].body == float(value))
            model.reserves[t].set_value(
                model.reserves[t].body >= sc._STATE["cfg"]["reserve_fraction"] * float(value)
            )
        result["realized"] = sc.solve_model(model)
        result["max_binary_rounding_error"] = error
    result["seconds"] = time.time() - start
    selected = select_planning_incumbent(previous, result)
    return {"key": job["key"], "attempt": result, "selected": selected}
