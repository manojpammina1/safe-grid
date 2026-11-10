"""Tune the Paper B neural arms independently on 2024 validation nMAE."""

from __future__ import annotations

import json
from dataclasses import replace
from math import isfinite
from pathlib import Path
from statistics import median

from safegrid.federated.validation import (
    fit_validation_neural_arm,
    load_validation_cohort,
    validation_nmae,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("configs/experiments/eia930_v5_gate.yaml")

CANDIDATES = [
    {"lr": 0.001, "label": "lr1e-3"},
    {"lr": 0.003, "label": "lr3e-3"},
    {"lr": 0.005, "label": "lr5e-3"},
    {"lr": 0.01, "label": "lr1e-2"},
]
DITTO_LAMBDAS = (0.01, 0.1, 1.0)


def main() -> int:
    config, _, clients, budget = load_validation_cohort(ROOT, ROOT / CONFIG)
    results: dict[str, list[dict]] = {}
    for arm in ("local", "centralized", "fedavg", "ditto"):
        results[arm] = []
        for candidate in CANDIDATES:
            label = candidate["label"]
            settings = {key: value for key, value in candidate.items() if key != "label"}
            strengths = DITTO_LAMBDAS if arm == "ditto" else (budget.ditto_lambda,)
            for strength in strengths:
                plan = replace(budget, **settings, ditto_lambda=strength)
                models, steps = fit_validation_neural_arm(arm, clients, plan, seed=int(config.seed))
                scores = list(validation_nmae(models, clients).values())
                if not scores or not all(isfinite(value) for value in scores):
                    raise ValueError("Candidate requires a finite validation nMAE for every BA")
                row = {"label": label, **settings, "median_validation_nmae": median(scores)}
                if arm == "ditto":
                    row["ditto_lambda"] = strength
                results[arm].append({**row, "budget": steps})

    best = {
        arm: min(candidates, key=lambda row: row["median_validation_nmae"])
        for arm, candidates in results.items()
    }
    out = ROOT / "outputs" / "publication" / "eia930-v5-validation-grid.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "split": "val",
                "objective": "median_validation_nmae",
                "candidates": results,
                "best": best,
            },
            handle,
            indent=2,
            allow_nan=False,
        )
    print(json.dumps(best, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
