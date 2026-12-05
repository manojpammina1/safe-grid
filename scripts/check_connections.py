"""Verify .env keys and connectivity for the default bulk EIA + LCD NOAA pipeline."""

from __future__ import annotations

import sys

from safegrid.config.connections import check_connections
from safegrid.config.env import load_dotenv
from safegrid.config.logging_config import setup_logging


def main() -> int:
    setup_logging(level="INFO", run_name="check_connections")
    load_dotenv()
    report = check_connections(probe_eia=True, probe_noaa=True, probe_lcd=True)
    for msg in report.messages:
        print(msg)
    print(
        f"\nSummary: EIA key={'yes' if report.eia_key_set else 'no'}, "
        f"NOAA token={'yes' if report.noaa_token_set else 'no'}, "
        f"EIA probe={report.eia_ok}, CDO probe={report.noaa_ok}, LCD probe={report.lcd_ok}"
    )
    print("\nDefault build (bulk_csv + featured weather):")
    print("  - EIA_API_KEY: optional (Zenodo bulk CSV)")
    print("  - NOAA_API_TOKEN: optional (hourly temps from LCD v2 CSV)")
    print("  - Needs: network access to zenodo.org + ncei.noaa.gov for first download")

    if report.ok:
        print("\nStatus: OK for default pipeline")
        return 0

    print("\nStatus: FAILED — fix LCD or EIA probe errors above")
    if not report.eia_key_set:
        print("EIA key (optional): https://www.eia.gov/opendata/register.php")
    if not report.noaa_token_set:
        print("NOAA token (optional): https://www.ncdc.noaa.gov/cdo-web/token")
    return 1


if __name__ == "__main__":
    sys.exit(main())
