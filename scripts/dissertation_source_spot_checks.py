"""Re-fetch sampled GRIB fields and verify header/point/cache identities.

This checks three fields per cached forecast product. It is not a historical
receiver receipt and does not claim every archived object's header was audited.
"""

import hashlib
import json
from pathlib import Path

import eccodes as ec
import pandas as pd
import requests

from safegrid.data.hrrr import decode_points


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs/dissertation_pre_meeting_v1"
    locations = json.loads((out / "weather/locations.json").read_text())
    records = []
    for product in ["hrrr06", "gfs12", "hrrr00target"]:
        paths = sorted(
            p for p in (out / "weather" / product).glob("*.json") if p.stem[:8].isdigit()
        )
        if not paths:
            raise RuntimeError(f"No fields for {product}")
        grid = json.loads((out / "weather" / product / "grid.json").read_text())
        for index in sorted(set([0, len(paths) // 2, len(paths) - 1])):
            stored = json.loads(paths[index].read_text())
            url = stored.get("url", "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/" + stored["key"])
            response = requests.get(
                url,
                headers={"Range": f"bytes={stored['first_byte']}-{stored['last_byte']}"},
                timeout=90,
            )
            response.raise_for_status()
            if response.status_code != 206:
                raise ValueError("Range request not honored")
            content = response.content
            if hashlib.sha256(content).hexdigest() != stored["field_sha256"]:
                raise ValueError("Archived field bytes changed")
            handle = ec.codes_new_from_message(content)
            try:
                header = {
                    k: ec.codes_get(handle, k)
                    for k in [
                        "dataDate",
                        "dataTime",
                        "validityDate",
                        "validityTime",
                        "forecastTime",
                        "stepUnits",
                        "shortName",
                        "level",
                    ]
                }
            finally:
                ec.codes_release(handle)

            def stamp(day, clock):
                return pd.Timestamp(str(day), tz="UTC") + pd.Timedelta(
                    hours=int(clock) // 100, minutes=int(clock) % 100
                )

            issued = stamp(header["dataDate"], header["dataTime"])
            valid = stamp(header["validityDate"], header["validityTime"])
            if issued != pd.Timestamp(stored["issue_time_utc"]) or valid != pd.Timestamp(
                stored["valid_time_utc"]
            ):
                raise ValueError("GRIB header does not match advertised issue/valid identity")
            values, _ = decode_points(content, locations, grid)
            maximum = max(abs(values[ba] - stored["points_f"][ba]) for ba in values)
            if maximum > 1e-10:
                raise ValueError("Decoded point differs from cache")
            records.append(
                {
                    "product": product,
                    "key": stored["key"],
                    "header": header,
                    "field_sha256_matches": True,
                    "issue_and_valid_match": True,
                    "point_max_abs_difference_f": maximum,
                }
            )
    (out / "source_header_spot_checks.json").write_text(
        json.dumps(
            {
                "scope": (
                    "three fields per product; archive identity, not historical receipt proof"
                ),
                "checks": records,
            },
            indent=2,
        )
    )
    print("Verified GRIB header/hash/point identities for", len(records), "sampled fields")


if __name__ == "__main__":
    main()
