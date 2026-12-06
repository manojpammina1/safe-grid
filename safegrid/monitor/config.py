"""Portable configuration; credentials are never part of public evidence."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = Path(os.environ.get("SAFEGRID_MONITOR_STATE", ROOT / "outputs/live_monitor_v2"))
PROTOCOL = ROOT / "configs/monitor_v2.json"
TRUST = ROOT / "configs/monitor_trust"


def settings():
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def api_key():
    key = os.environ.get("EIA_API_KEY", "").strip()
    if not key and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.strip().startswith("EIA_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    return key


def metadata():
    import pandas as pd

    from safegrid.data.noaa import BA_REPORTING_TIMEZONE, BA_STATION_WBAN, PROPOSED_BA_STATION_WBAN

    grid = json.loads((ROOT / "data/raw/hrrr/grid_locations.json").read_text())
    inventory = pd.read_csv(ROOT / "data/raw/noaa/isd-history-approved-20261110.csv", dtype=str)
    stations = {**BA_STATION_WBAN, **PROPOSED_BA_STATION_WBAN}
    result = {}
    for ba in sorted(grid["points"]):
        rows = (
            inventory.loc[(inventory.WBAN == stations[ba]) & (inventory.USAF != "999999")]
            .dropna(subset=["LAT", "LON"])
            .sort_values("END")
        )
        row = rows.iloc[-1]
        result[ba] = dict(
            timezone=BA_REPORTING_TIMEZONE[ba],
            wban=stations[ba],
            station=str(row["STATION NAME"]),
            icao=str(row.ICAO).strip(),
            lat=float(row.LAT),
            lon=float(row.LON),
            **grid["points"][ba],
        )
    return result
