"""CLI entry points for Safe-Grid."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="safegrid", description="Safe-Grid research toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("data", help="Build dataset parquet from config")
    build.add_argument("--config", required=True, help="Hydra config name or path")
    build.add_argument("hydra_args", nargs=argparse.REMAINDER)

    exp = sub.add_parser("experiment", help="Run a forecasting experiment")
    exp.add_argument("--config", required=True, help="Hydra config name or path")
    exp.add_argument("hydra_args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)

    if args.command == "data":
        from scripts.build_data import main as build_main

        hydra_argv = ["--config-name", args.config.replace("configs/", "").replace(".yaml", "")]
        hydra_argv.extend(args.hydra_args or [])
        build_main(hydra_argv)
    elif args.command == "experiment":
        from scripts.run_experiment import main as exp_main

        hydra_argv = ["--config-name", args.config.replace("configs/", "").replace(".yaml", "")]
        hydra_argv.extend(args.hydra_args or [])
        exp_main(hydra_argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
