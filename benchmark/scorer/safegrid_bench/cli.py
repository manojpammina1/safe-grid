"""Command-line access to the standalone released-data evaluator."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .scorer import Benchmark, validate_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "score"])
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--split", required=True)
    parser.add_argument("--cohort", choices=["common", "primary"], default="common")
    parser.add_argument("--cell", default="dfout_wfcst")
    parser.add_argument("--quality-screen", action="store_true")
    parser.add_argument("--task", choices=["full", "cold"], default="full")
    parser.add_argument("--history-days", nargs="+", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--per-ba", type=Path)
    args = parser.parse_args()
    try:
        benchmark = Benchmark(args.root)
        predictions = pd.read_parquet(args.predictions)
        if args.task == "cold" and args.quality_screen:
            raise ValueError("The registered cold-start track has no quality-screened variant")
        if args.task == "cold" and args.cohort != "common":
            raise ValueError("Cold start uses the registered common comparison cohort")
        if args.command == "validate":
            expected = (
                benchmark.cold_expected(args.split, args.history_days)
                if args.task == "cold"
                else benchmark.expected(args.split, args.cohort)
            )
            rows = validate_predictions(
                predictions, expected, group_keys=["k", "onboarding"] if args.task == "cold" else []
            )
            summary = {"valid": True, "rows": len(rows), "seeds": int(rows.seed.nunique())}
        else:
            if args.task == "cold":
                _, per_ba, summary = benchmark.cold_start(
                    predictions, args.split, args.history_days
                )
            else:
                _, per_ba, summary = benchmark.full_history(
                    predictions, args.split, args.cohort, args.quality_screen, args.cell
                )
            if args.per_ba:
                args.per_ba.parent.mkdir(parents=True, exist_ok=True)
                per_ba.to_csv(args.per_ba, index=False)
        text = json.dumps(summary, indent=2, allow_nan=False)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Benchmark validation failed: {exc}\n")


if __name__ == "__main__":
    main()
