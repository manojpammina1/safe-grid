"""Pinned PGLIB-UC single-bus commitment and fixed-commitment redispatch.

The upstream model is executed unchanged up to solver selection. Extensions:
first 24 hours, scaled BA load shapes, fixed 5% reserve, penalized shortage/spill,
and a fixed-commitment perfect-information redispatch LP. This is a test-system
simulation, not a reconstruction of any balancing authority's operating cost.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

_STATE = {}


def build_reference_start(source, cfg):
    """Use benchmark demand only; never initialize with evaluation actuals."""
    import pyomo.environ as pyo

    source = Path(source)
    destination = source / "reference_mip_start.json"
    if destination.exists():
        print("Reference starting commitment already exists; preserved", flush=True)
        return
    settings = dict(cfg)
    settings["solver_time_limit_s"] = 120
    initialize(source, settings)
    model = build_model(_STATE["case"]["demand"][:24])
    result = solve_model(model)
    if not result["has_solution"] or result["gap_fraction"] > settings["mip_gap"]:
        raise RuntimeError(
            "Reference warm start did not meet the declared gap; inspect before running"
        )
    values = {
        key: {
            g: [round(pyo.value(getattr(model, key)[g, t])) for t in range(1, 25)]
            for g in _STATE["case"]["thermal_generators"]
        }
        for key in ["ug", "vg", "wg"]
    }
    destination.write_text(json.dumps(values), encoding="utf-8")
    (source / "reference_mip_start_solver.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print("Reference starting commitment saved", result, flush=True)


def initialize(source, cfg):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    source = Path(source)
    case = json.loads((source / "rts_gmlc/2020-01-27.json").read_text())
    text = (source / "uc_model.py").read_text()
    text = (
        "from pyomo.environ import *\n"
        + text[
            text.index('thermal_gens = data["thermal_generators"]') : text.index(
                'print("model setup complete")'
            )
        ]
    )
    text = text.replace(
        'print("building model")', "# Upstream console output suppressed; equations unchanged."
    )
    _STATE.update(case=case, code=compile(text, "pinned_pglib_uc_model", "exec"), cfg=cfg)
    start_path = source / "reference_mip_start.json"
    _STATE["mip_start"] = json.loads(start_path.read_text()) if start_path.exists() else {}
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)


def build_model(demand):
    import pyomo.environ as pyo

    cfg = _STATE["cfg"]
    data = copy.deepcopy(_STATE["case"])
    hours = len(demand)
    data["time_periods"] = hours
    data["demand"] = list(map(float, demand))
    data["reserves"] = (cfg["reserve_fraction"] * np.asarray(demand)).tolist()
    for g in data["renewable_generators"].values():
        for key in ["power_output_minimum", "power_output_maximum"]:
            g[key] = g[key][:hours]
    scope = {"data": data}
    exec(_STATE["code"], scope)
    model = scope["m"]
    model.shed = pyo.Var(range(1, hours + 1), within=pyo.NonNegativeReals)
    model.spill = pyo.Var(range(1, hours + 1), within=pyo.NonNegativeReals)
    model.reserve_short = pyo.Var(range(1, hours + 1), within=pyo.NonNegativeReals)
    for t in range(1, hours + 1):
        lhs = model.demand[t].body
        model.demand[t].set_value(lhs + model.shed[t] - model.spill[t] == float(demand[t - 1]))
        lhs = model.reserves[t].body
        model.reserves[t].set_value(lhs + model.reserve_short[t] >= data["reserves"][t - 1])
    model.obj.set_value(
        model.obj.expr
        + sum(
            cfg["load_shed_penalty_per_mwh"] * model.shed[t]
            + cfg["spill_penalty_per_mwh"] * model.spill[t]
            + 1000 * model.reserve_short[t]
            for t in range(1, hours + 1)
        )
    )
    for key, values in _STATE.get("mip_start", {}).items():
        for g, sequence in values.items():
            for t, value in enumerate(sequence[:hours], 1):
                getattr(model, key)[g, t].set_value(value)
    return model


def solve_model(model, limit=None, relax_fixed=False):
    import pyomo.environ as pyo

    solver = pyo.SolverFactory("highs")
    solver.options["threads"] = 1
    solver.options["time_limit"] = limit or _STATE["cfg"]["solver_time_limit_s"]
    solver.options["mip_rel_gap"] = _STATE["cfg"]["mip_gap"]
    solver.config.warmstart_discrete_vars = True
    t = time.time()
    result = solver.solve(model, load_solutions=False)
    condition = str(result.solver.termination_condition)
    if len(result.solution) == 0:
        return {"status": condition, "has_solution": False, "seconds": time.time() - t}
    model.solutions.load_from(result)
    violations = []
    for constraint in model.component_data_objects(pyo.Constraint, active=True):
        body = pyo.value(constraint.body)
        if constraint.lower is not None:
            violations.append(max(0.0, pyo.value(constraint.lower) - body))
        if constraint.upper is not None:
            violations.append(max(0.0, body - pyo.value(constraint.upper)))
    lb = (
        float(result.problem.lower_bound)
        if result.problem.lower_bound is not None
        else float("nan")
    )
    ub = float(pyo.value(model.obj))
    return {
        "status": condition,
        "has_solution": True,
        "seconds": time.time() - t,
        "objective": ub,
        "lower_bound": lb,
        "gap_fraction": max(0.0, (ub - lb) / max(abs(ub), 1)),
        "max_constraint_violation": max(violations, default=0.0),
        "shed_mwh": float(sum(pyo.value(v) for v in model.shed.values())),
        "reserve_short_mwh": float(sum(pyo.value(v) for v in model.reserve_short.values())),
        "spill_mwh": float(sum(pyo.value(v) for v in model.spill.values())),
    }


def schedule_job(job):
    import pyomo.environ as pyo

    start = time.time()
    forecast, actual = np.asarray(job["forecast"]), np.asarray(job["actual"])
    model = build_model(forecast)
    planned = solve_model(model)
    if not planned["has_solution"]:
        return {"key": job["key"], "planned": planned, "seconds": time.time() - start}
    # Day-ahead binary decisions persist. Recourse changes only dispatch/reserves.
    binary_error = 0.0
    for component in [model.ug, model.vg, model.wg, model.dg]:
        for variable in component.values():
            raw = pyo.value(variable)
            binary_error = max(binary_error, abs(raw - round(raw)))
            variable.fix(round(raw))
    for t, value in enumerate(actual, 1):
        # Constraint body excludes its right-hand side in the upstream equality.
        model.demand[t].set_value(model.demand[t].body == float(value))
        model.reserves[t].set_value(
            model.reserves[t].body >= _STATE["cfg"]["reserve_fraction"] * float(value)
        )
    actual_result = solve_model(model)
    return {
        "key": job["key"],
        "planned": planned,
        "realized": actual_result,
        "max_binary_rounding_error": binary_error,
        "seconds": time.time() - start,
    }


def run_scheduling(root, out, cfg, workers):
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    with np.load(out / "action_bank.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    meta = pd.read_parquet(out / "action_bank_index.parquet")
    source = out / "uc_source"
    build_reference_start(source, cfg["uc"])
    selected_scenarios = [
        "clean",
        "fresh_neg2",
        "persistent_neg2",
        "both_products_neg2",
        "adaptive_direction",
        "withheld",
        "policy_aware_gate",
        "policy_aware_selector",
    ]
    selected_days = cfg["uc"]["selected_days_per_window"]
    eligible = (
        (meta.study_split == "exposed_exploratory")
        & meta.scenario.isin(selected_scenarios)
        & pd.to_datetime(meta.local_day).dt.day.isin(selected_days)
    )
    base_case = json.loads((source / "rts_gmlc/2020-01-27.json").read_text())
    scale = np.mean(base_case["demand"][:24])
    policies = [k[7:] for k in data if k.startswith("policy_")]
    jobs, lookup = {}, []
    cache = out / "uc_jobs_warmstart_v2"
    cache.mkdir(exist_ok=True)

    def add_job(forecast, actual):
        key = hashlib.sha256(np.asarray([forecast, actual], dtype="<f8").tobytes()).hexdigest()
        if key not in jobs:
            jobs[key] = {"key": key, "forecast": forecast.tolist(), "actual": actual.tolist()}
        return key

    for i in np.flatnonzero(eligible):
        row = meta.iloc[i]
        factor = scale / (float(row.normalizer) / 24)
        actual = data["actuals"][i] * factor
        for policy in policies:
            action = int(data["policy_" + policy][i])
            forecast = data["banks"][i, action] * factor
            lookup.append(
                {
                    **row.to_dict(),
                    "policy": policy,
                    "action": action,
                    "job_key": add_job(forecast, actual),
                    "scale_factor": factor,
                }
            )
        lookup.append(
            {
                **row.to_dict(),
                "policy": "perfect_foresight_comparator",
                "action": -1,
                "job_key": add_job(actual, actual),
                "scale_factor": factor,
            }
        )
    pd.DataFrame(lookup).to_parquet(out / "uc_job_lookup.parquet", index=False)

    def write(path, value):
        Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")

    write(
        out / "uc_design_warmstart_v2.json",
        {
            "unique_jobs": len(jobs),
            "policy_cells": len(lookup),
            "workers": workers,
            "scenarios": selected_scenarios,
            "selected_days": selected_days,
            "config": cfg["uc"],
            "additional_assumptions": [
                "reserve shortfall penalty 1000 per MW-hour (assumed)",
                "first24h renewable profiles held identical and known in both stages",
                "24h single-day reset, no network or contingency constraints",
                "real-time LP knows all 24 actual hours; optimistic recourse "
                "under fixed day-ahead commitments",
                "perfect foresight comparator is feasible incumbent, "
                "not claimed exact when solver gap nonzero",
            ],
        },
    )
    pending = [job for key, job in jobs.items() if not (cache / (key + ".json")).exists()]
    print("UC jobs", len(jobs), "pending", len(pending), "workers", workers, flush=True)
    errors = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=initialize, initargs=(str(source), cfg["uc"])
    ) as pool:
        futures = {pool.submit(schedule_job, job): job["key"] for job in pending}
        for k, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            try:
                result = future.result()
                write(cache / (key + ".json"), result)
            except Exception as exc:
                errors.append({"key": key, "error": str(exc)})
            if k % 25 == 0 or k == len(pending):
                print("UC", k, "/", len(pending), "errors", len(errors), flush=True)
    write(out / "uc_errors_warmstart_v2.json", errors)
    if errors:
        raise RuntimeError(f"{len(errors)} UC errors; inspect and resume")
    records = []
    for item in lookup:
        result = json.loads((cache / (item["job_key"] + ".json")).read_text())
        records.append(
            {
                **item,
                **{"plan_" + k: v for k, v in result["planned"].items()},
                **{"realized_" + k: v for k, v in result.get("realized", {}).items()},
                "max_binary_rounding_error": result.get("max_binary_rounding_error"),
            }
        )
    output = pd.DataFrame(records)
    output.to_parquet(out / "uc_daily.parquet", index=False)
    print("UC completed", len(output), "cells", flush=True)
