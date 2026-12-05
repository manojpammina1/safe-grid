"""Package an existing verified export locally; no deposit or upload occurs."""

import argparse
import json
from pathlib import Path

from safegrid.benchmark.archive import package_candidate
from safegrid.benchmark.export import write_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or args.report.resolve().is_relative_to(args.candidate.resolve()):
        raise FileExistsError("Use a new report outside the immutable candidate directory")
    report = package_candidate(args.candidate, args.archive)
    write_json(args.report, report)
    print(json.dumps(report), flush=True)
