"""Operations entry point. Scheduled commands do not launch visible windows."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

from .config import STATE


@contextmanager
def single_process(state, name):
    """OS releases locks on process death; no stale-lock deletion is needed."""
    state.mkdir(parents=True, exist_ok=True)
    with (state / (name + ".lock")).open("a+b") as handle:
        handle.seek(0)
        handle.write(b"0")
        handle.flush()
        handle.seek(0)
        import os

        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description="SAFE-GRID engineering shadow monitor V2")
    parser.add_argument(
        "command",
        choices=[
            "init",
            "collect",
            "train",
            "preview",
            "dispatch",
            "score",
            "audit",
            "export",
            "backup",
        ],
    )
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--ba", default="DUK")
    parser.add_argument("--target")
    parser.add_argument("--run-id")
    parser.add_argument("--maturity", type=int, default=72)
    parser.add_argument("--sources", default="eia930,hrrr,ecmwf,metar")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command in {"collect", "train", "preview", "dispatch", "score"}:
        from safegrid.research_policy import require_monitoring_authorization

        require_monitoring_authorization()
    from . import db

    db.init(args.state)
    with single_process(args.state, args.command):
        if args.command == "init":
            result = {"state": str(args.state), "status": "initialized"}
        elif args.command == "collect":
            from .collector import run_once

            result = run_once(args.state, args.sources.split(","))
        elif args.command == "train":
            from .models import train_release

            result = train_release(args.state)
        elif args.command == "preview":
            from .forecast import run_forecast

            if not args.target:
                from datetime import timedelta
                from zoneinfo import ZoneInfo

                from .config import metadata
                from .core import now

                args.target = (
                    now().astimezone(ZoneInfo(metadata()[args.ba]["timezone"])).date()
                    + timedelta(days=1)
                ).isoformat()
            result = run_forecast(args.state, args.ba, args.target)
        elif args.command == "dispatch":
            from .core import now, us
            from .forecast import dispatch, score

            result = dispatch(args.state)
            # Bounded scoring of live V2 runs only; no historical dataset is opened.
            for run in db.query(
                args.state,
                "SELECT id FROM forecast_runs WHERE cutoff_us BETWEEN ? AND ? "
                "ORDER BY cutoff_us DESC LIMIT 160",
                (us(now()) - 14 * 86400 * 1_000_000, us(now()) - 86400 * 1_000_000),
            ):
                for maturity in (24, 72, 168):
                    if db.query(
                        args.state,
                        "SELECT id FROM score_runs WHERE run_id=? AND maturity_hours=?",
                        (run["id"], maturity),
                    ):
                        continue
                    try:
                        score(args.state, run["id"], maturity)
                    except ValueError:
                        pass
        elif args.command == "score":
            from .forecast import score

            result = score(args.state, args.run_id, args.maturity)
        elif args.command == "audit":
            from .evidence import audit

            result = audit(args.state)
        else:
            from .evidence import backup, export_public

            if not args.output:
                parser.error("export/backup requires --output")
            result = (backup if args.command == "backup" else export_public)(
                args.state, args.output
            )
    print(json.dumps(result, indent=2, default=str))
    if args.command == "collect" and result["failed_sources"]:
        raise SystemExit(2)
    if args.command == "audit" and result["status"] != "Passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
