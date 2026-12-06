"""Resume quality-targeted planning refinements; preserve all screening results."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from safegrid.pilot.research_inputs import check_exploratory_calendar
from safegrid.pilot.scheduling_refinement import bank_job, initialize, refine_job


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    out = ROOT / "outputs/dissertation_pre_meeting_v1"
    check_exploratory_calendar(out / "action_bank_index.parquet")
    settings = json.loads((ROOT / "configs/dissertation_uc_refinement.json").read_text())
    original = json.loads((ROOT / "configs/dissertation_pre_meeting_v1.json").read_text())["uc"]
    source = out / "uc_source"
    folder = out / "uc_refinement"
    folder.mkdir(exist_ok=True)
    bank = folder / "warm_start_bank"
    bank.mkdir(exist_ok=True)
    bank_cfg = {**original, "solver_time_limit_s": settings["bank_limit_seconds"]}
    missing = [
        x for x in settings["warm_start_scales"] if not (bank / f"scale_{x:.1f}.json").exists()
    ]
    print("Preparing benchmark-only warm starts", len(missing), flush=True)
    with ProcessPoolExecutor(
        max_workers=8, initializer=initialize, initargs=(str(source), bank_cfg)
    ) as pool:
        futures = {pool.submit(bank_job, scale): scale for scale in missing}
        for future in as_completed(futures):
            scale = futures[future]
            result = future.result()
            write(bank / f"scale_{scale:.1f}.json", result)
            print("Warm start", scale, "gap", result["planned"].get("gap_fraction"), flush=True)
    meta = pd.read_parquet(out / "action_bank_index.parquet")
    index = {(r.ba_id, r.local_day, r.scenario): i for i, r in meta.iterrows()}
    with np.load(out / "action_bank.npz") as arrays:
        forecasts, actuals = arrays["banks"], arrays["actuals"]
    data = pd.read_parquet(out / "uc_daily.parquet")
    unique = data.drop_duplicates("job_key")
    best = {}
    inputs = {}
    for row in unique.itertuples():
        best[row.job_key] = json.loads(
            (out / "uc_jobs_warmstart_v2" / (row.job_key + ".json")).read_text()
        )
        i = index[row.ba_id, row.local_day, row.scenario]
        actual = actuals[i] * row.scale_factor
        forecast = actual if row.action == -1 else forecasts[i, row.action] * row.scale_factor
        inputs[row.job_key] = {
            "key": row.job_key,
            "forecast": forecast.tolist(),
            "actual": actual.tolist(),
        }
    for limit in settings["refinement_limits_seconds"]:
        stage = folder / f"budget_{limit}s"
        stage.mkdir(exist_ok=True)
        # Replaying a finished stage uses its stored, planning-selected result.
        for path in stage.glob("*.json"):
            result = json.loads(path.read_text())
            best[result["key"]] = result["selected"]
        pending = [
            key
            for key, r in best.items()
            if r["planned"].get("gap_fraction", 1) > settings["target_relative_gap"] + 1e-6
            and not (stage / (key + ".json")).exists()
        ]
        print("Refinement budget", limit, "seconds; pending", len(pending), flush=True)
        cfg = {**original, "solver_time_limit_s": limit}
        with ProcessPoolExecutor(
            max_workers=settings["workers"],
            initializer=initialize,
            initargs=(str(source), cfg, str(bank)),
        ) as pool:
            futures = {
                pool.submit(refine_job, {**inputs[key], "old": best[key]}): key for key in pending
            }
            for i, future in enumerate(as_completed(futures), 1):
                key = futures[future]
                result = future.result()
                write(stage / (key + ".json"), result)
                best[key] = result["selected"]
                if i % 20 == 0 or i == len(pending):
                    remaining = sum(
                        r["planned"].get("gap_fraction", 1) > 0.020001 for r in best.values()
                    )
                    print(
                        "Refined", i, "/", len(pending), "still above target", remaining, flush=True
                    )
    records = []
    for row in data.to_dict("records"):
        result = best[row["job_key"]]
        clean = {
            k: v
            for k, v in row.items()
            if not k.startswith(("plan_", "realized_")) and k != "max_binary_rounding_error"
        }
        clean.update({"plan_" + k: v for k, v in result["planned"].items()})
        clean.update({"realized_" + k: v for k, v in result["realized"].items()})
        clean["max_binary_rounding_error"] = result.get("max_binary_rounding_error", 0)
        records.append(clean)
    refined = pd.DataFrame(records)
    refined.to_parquet(out / "uc_daily_refined.parquet", index=False)
    gaps = [r["planned"]["gap_fraction"] for r in best.values()]
    summary = {
        "status": "numerical precision refinement; security policies and forecasts unchanged",
        "unique_jobs": len(best),
        "screening_above_target": int((unique.plan_gap_fraction > 0.020001).sum()),
        "final_above_target": int(np.sum(np.asarray(gaps) > 0.020001)),
        "median_final_gap": float(np.median(gaps)),
        "maximum_final_gap": float(max(gaps)),
        "selection": settings["incumbent_selection"],
        "settings": settings,
    }
    write(out / "uc_refinement_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
