"""Bounded public-feed capture with exact bytes and explicit coverage failures."""

from __future__ import annotations

import json
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta

import numpy as np
import requests

from . import db
from .config import ROOT, api_key, metadata
from .core import UTC, calendar, canonical, clean_error, finite, now, read_object, store, us
from .rfc3161 import anchor_receipts

EIA = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
ECMWF = "https://data.ecmwf.int/forecasts"
METAR = "https://aviationweather.gov/api/data/metar"
DECODE_LOCK = threading.Lock()


def receipt(state, run, source, raw, meta, started=None, received=None, issue=None, private=False):
    received = received or now()
    sha, path = store(state, raw, private=private)
    identifier = uuid.uuid4().hex
    manifest = dict(
        version=2,
        receipt_id=identifier,
        source=source,
        capture_started_us=us(started or received),
        received_us=us(received),
        issue_us=us(issue) if issue else None,
        payload_sha256=sha,
        evidence="exact response bytes" if source != "weather_extract" else "derived extract",
        metadata=meta,
    )
    msha, mpath = store(state, canonical(manifest))
    with db.connect(state) as conn:
        conn.execute(
            "INSERT INTO receipts VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                identifier,
                run,
                source,
                us(received),
                us(issue) if issue else None,
                sha,
                path,
                msha,
                mpath,
                canonical(meta).decode(),
            ),
        )
    return identifier


def fetch(
    state,
    run,
    source,
    url,
    *,
    params=None,
    headers=None,
    private=False,
    immutable_cache=False,
    expected_range=None,
):
    safe_params = {k: v for k, v in (params or {}).items() if k != "api_key"}
    key = canonical(dict(url=url, params=safe_params, range=expected_range)).decode()
    if immutable_cache:
        old = db.query(
            state,
            "SELECT * FROM receipts WHERE source=? AND json_extract(metadata,'$.request_key')=? "
            "ORDER BY received_us DESC LIMIT 1",
            (source, key),
        )
        if old and json.loads(old[0]["metadata"]).get("status") in (200, 206):
            row = old[0]
            recorded = json.loads(row["metadata"])
            if not expected_range or (
                recorded.get("status") == 206
                and str(recorded.get("content_range", "")).startswith(
                    f"bytes {expected_range[0]}-{expected_range[1]}/"
                )
            ):
                return read_object(state, row["payload_sha"], row["payload_path"]), row["id"]
    started = now()
    response = requests.get(url, params=params, headers=headers, timeout=(10, 50))
    received = now()
    # Save failures too; never retain secret URLs in the public ledger.
    meta = dict(
        url=url,
        params=safe_params,
        request_key=key,
        status=response.status_code,
        content_type=response.headers.get("Content-Type"),
        last_modified=response.headers.get("Last-Modified"),
        content_range=response.headers.get("Content-Range"),
    )
    rid = receipt(state, run, source, response.content, meta, started, received, private=private)
    response.raise_for_status()
    if expected_range:
        first, last = expected_range
        cr = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not cr.startswith(f"bytes {first}-{last}/"):
            raise ValueError("Server did not honor the exact GRIB byte range")
        if len(response.content) != last - first + 1:
            raise ValueError("Truncated GRIB byte range")
    return response.content, rid


def eia_period(period):
    from datetime import datetime

    return datetime.strptime(period, "%Y-%m-%dT%H").replace(tzinfo=UTC) - timedelta(hours=1)


def collect_eia(state, run, meta):
    key = api_key()
    if not key:
        raise RuntimeError("Missing EIA_API_KEY")
    coverage = {}
    for ba in meta:
        try:
            raw, rid = fetch(
                state,
                run,
                "eia930",
                EIA,
                private=True,
                params={
                    "api_key": key,
                    "frequency": "hourly",
                    "data[0]": "value",
                    "facets[respondent][]": ba,
                    "facets[type][]": "D",
                    "length": 192,
                    "sort[0][column]": "period",
                    "sort[0][direction]": "desc",
                },
            )
            data = json.loads(raw).get("response", {}).get("data", [])
            if not data:
                raise ValueError("Empty EIA response")
            rows, invalid = [], 0
            for item in data:
                try:
                    valid = eia_period(item["period"])
                    if item["respondent"] != ba or item["type"] != "D":
                        raise ValueError("Unexpected EIA identity")
                    rows.append((rid, ba, us(valid), finite(item.get("value")), "D"))
                except (ValueError, KeyError, TypeError):
                    invalid += 1
            with db.connect(state) as conn:
                conn.executemany(
                    "INSERT INTO eia_observations(receipt_id,ba,valid_us,value,provider_type) "
                    "VALUES(?,?,?,?,?)",
                    rows,
                )
            coverage[ba] = dict(
                rows=len(rows),
                malformed=invalid,
                requested=192,
                adjusted_values="not supplied by this D-only endpoint",
            )
            db.event(
                state,
                run,
                "eia930",
                "partial" if invalid or len(rows) < 192 else "ok",
                {"ba": ba, **coverage[ba]},
            )
        except Exception as exc:
            coverage[ba] = dict(rows=0, malformed=0, error=clean_error(exc))
            db.event(state, run, "eia930", "failed", {"ba": ba, "error": clean_error(exc)})
        finally:
            time.sleep(0.25)
    return dict(
        coverage=coverage,
        missing_bas=[ba for ba, r in coverage.items() if r["rows"] < 192 or r.get("malformed")],
    )


def target_hours(meta, at):
    from zoneinfo import ZoneInfo

    targets = {}
    for ba, item in meta.items():
        day = (at.astimezone(ZoneInfo(item["timezone"])).date() + timedelta(days=1)).isoformat()
        targets[ba] = calendar(day, item["timezone"])
    return targets


def required_leads(issue, hours, step=1):
    values = [
        (t.to_pydatetime() - issue).total_seconds() / 3600 for cal in hours.values() for t in cal
    ]
    low, high = min(values), max(values)
    if low < 0 or high > 48:
        raise ValueError("Target day exceeds this forecast run's 48-hour horizon")
    return list(range(math.floor(low / step) * step, math.ceil(high / step) * step + 1, step))


def decode_temperature(raw, source, issue, lead, meta):
    import eccodes as ec

    with DECODE_LOCK:
        handle = ec.codes_new_from_message(raw)
        try:
            short = ec.codes_get(handle, "shortName")
            if (
                short not in ("2t", "t")
                or ec.codes_get(handle, "typeOfLevel") != "heightAboveGround"
            ):
                raise ValueError("Wrong GRIB parameter or level")
            if ec.codes_get(handle, "level") != 2 or ec.codes_get(handle, "units") != "K":
                raise ValueError("Wrong GRIB temperature height or units")
            issued = (
                str(ec.codes_get(handle, "dataDate")) + f"{ec.codes_get(handle, 'dataTime'):04d}"
            )
            valid = (
                str(ec.codes_get(handle, "validityDate"))
                + f"{ec.codes_get(handle, 'validityTime'):04d}"
            )
            if issued != issue.strftime("%Y%m%d%H%M") or valid != (
                issue + timedelta(hours=lead)
            ).strftime("%Y%m%d%H%M"):
                raise ValueError("GRIB issue or validity disagrees with requested run")
            if source == "hrrr":
                grid = json.loads((ROOT / "data/raw/hrrr/grid_locations.json").read_text())
                if ec.codes_get(handle, "md5GridSection") != grid["md5_grid_section"]:
                    raise ValueError("HRRR grid changed; saved point indices are invalid")
                values = ec.codes_get_elements(
                    handle, "values", [m["index"] for m in meta.values()]
                )
            else:
                if ec.codes_get(handle, "gridType") != "regular_ll":
                    raise ValueError("Unexpected ECMWF grid")
                if abs(float(ec.codes_get(handle, "iDirectionIncrementInDegrees")) - 0.25) > 1e-6:
                    raise ValueError("ECMWF resolution changed")
                values = [
                    ec.codes_grib_find_nearest(handle, m["lat"], m["lon"] % 360, npoints=1)[0][
                        "value"
                    ]
                    for m in meta.values()
                ]
            temperatures = (np.array(values, dtype=float) - 273.15) * 1.8 + 32
            if (
                not np.isfinite(temperatures).all()
                or ((temperatures < -130) | (temperatures > 150)).any()
            ):
                raise ValueError("Invalid extracted temperature")
            return dict(zip(meta, temperatures.tolist()))
        finally:
            ec.codes_release(handle)


def fetch_weather_step(state, run, source, issue, lead, meta):
    day, cycle = issue.strftime("%Y%m%d"), issue.hour
    if source == "hrrr":
        url = f"{HRRR}/hrrr.{day}/conus/hrrr.t{cycle:02d}z.wrfsfcf{lead:02d}.grib2"
        index, idx_id = fetch(state, run, "hrrr_index", url + ".idx", immutable_cache=True)
        lines = index.decode().splitlines()
        i = next(i for i, line in enumerate(lines) if ":TMP:2 m above ground:" in line)
        if i + 1 >= len(lines):
            raise ValueError("Temperature index has no terminating range")
        first, last = int(lines[i].split(":")[1]), int(lines[i + 1].split(":")[1]) - 1
    else:
        base = f"{ECMWF}/{day}/{cycle:02d}z/ifs/0p25/oper/{day}{cycle:02d}0000-{lead}h-oper-fc"
        index, idx_id = fetch(state, run, "ecmwf_index", base + ".index", immutable_cache=True)
        entry = next(
            item
            for line in index.decode().splitlines()
            if (item := json.loads(line)).get("param") == "2t"
        )
        first, last = int(entry["_offset"]), int(entry["_offset"]) + int(entry["_length"]) - 1
        url = base + ".grib2"
    raw, field_id = fetch(
        state,
        run,
        source + "_grib",
        url,
        headers={"Range": f"bytes={first}-{last}"},
        immutable_cache=True,
        expected_range=(first, last),
    )
    return decode_temperature(raw, source, issue, lead, meta), [idx_id, field_id]


def collect_weather(state, run, meta, source):
    at = now()
    hours = target_hours(meta, at)
    latest = at.replace(
        hour=at.hour // (6 if source == "hrrr" else 12) * (6 if source == "hrrr" else 12),
        minute=0,
        second=0,
        microsecond=0,
    )
    successes = []
    wanted = 2 if source == "hrrr" else 1
    counts = dict.fromkeys(meta, 0)
    for offset in range(5 if source == "hrrr" else 3):
        issue = latest - timedelta(hours=offset * (6 if source == "hrrr" else 12))
        try:
            # Midnight happens at different UTC instants. One BA needing a day
            # beyond f48 must not block another BA's still-upcoming decision.
            covered = {}
            for ba, cal in hours.items():
                if counts[ba] >= wanted:
                    continue
                try:
                    required_leads(issue, {ba: cal}, step=1 if source == "hrrr" else 3)
                except ValueError:
                    continue
                covered[ba] = cal
            if not covered:
                continue
            leads = required_leads(issue, covered, step=1 if source == "hrrr" else 3)
            subset = {ba: meta[ba] for ba in covered}
            fields, refs = {}, []
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = {
                    pool.submit(fetch_weather_step, state, run, source, issue, ld, subset): ld
                    for ld in leads
                }
                for job in as_completed(jobs):
                    values, ids = job.result()
                    fields[jobs[job]] = values
                    refs.extend(ids)
            extracts = []
            for ba, cal in covered.items():
                x = [(t.to_pydatetime() - issue).total_seconds() / 3600 for t in cal]
                y = np.interp(x, leads, [fields[ld][ba] for ld in leads])
                extracts.extend(
                    dict(ba=ba, valid_us=us(t.to_pydatetime()), temp_f=float(v))
                    for t, v in zip(cal, y)
                )
            rid = receipt(
                state,
                run,
                "weather_extract",
                canonical(extracts),
                dict(
                    model=source,
                    raw_receipts=sorted(set(refs)),
                    expected={b: len(c) for b, c in covered.items()},
                    interpolation="none"
                    if source == "hrrr"
                    else "linear between bracketing 3h forecasts",
                ),
                issue=issue,
            )
            with db.connect(state) as conn:
                conn.executemany(
                    "INSERT INTO weather_points(receipt_id,ba,valid_us,temp_f,kind) "
                    "VALUES(?,?,?,?,?)",
                    [(rid, e["ba"], e["valid_us"], e["temp_f"], "forecast") for e in extracts],
                )
            successes.append(dict(issue=issue.isoformat(), receipt_id=rid, hours=len(extracts)))
            # Two complete HRRR runs support a real cached baseline; one IFS reference is enough.
            for ba in covered:
                counts[ba] += 1
            if all(c >= wanted for c in counts.values()):
                break
        except Exception as exc:
            db.event(
                state,
                run,
                source,
                "candidate_rejected",
                dict(issue=issue.isoformat(), error=clean_error(exc)),
            )
    if not successes:
        raise RuntimeError("No complete verified weather cycle; terminal filling is forbidden")
    return dict(
        cycles=successes,
        complete_cycles_by_ba=counts,
        missing_bas=[ba for ba, count in counts.items() if count < wanted],
        cached_available=all(c >= 2 for c in counts.values()) if source == "hrrr" else None,
    )


def collect_metar(state, run, meta):
    # Two-hour requests in batches of five prevent the common 400-result truncation.
    stations = sorted({m["icao"] for m in meta.values() if len(m["icao"]) == 4})
    count = 0
    for start in range(0, len(stations), 5):
        batch = stations[start : start + 5]
        raw, rid = fetch(
            state,
            run,
            "metar",
            METAR,
            params={"ids": ",".join(batch), "format": "json", "hours": 2},
        )
        data = json.loads(raw)
        if not isinstance(data, list) or len(data) >= 400:
            raise ValueError("METAR response may be truncated")
        received = db.query(state, "SELECT received_us FROM receipts WHERE id=?", (rid,))[0][
            "received_us"
        ]
        candidates = {}
        quarantined = 0
        for row in data:
            temp = finite(row.get("temp"))
            stamp = finite(row.get("obsTime"))
            if (
                stamp is None
                or temp is None
                or not -90 <= temp <= 65
                or stamp * 1_000_000 > received
            ):
                quarantined += 1
                continue
            for ba, m in meta.items():
                if m["icao"] == row.get("icaoId"):
                    candidates[(ba, round(stamp * 1_000_000))] = temp * 1.8 + 32
        with db.connect(state) as conn:
            conn.executemany(
                "INSERT INTO weather_points(receipt_id,ba,valid_us,temp_f,kind) VALUES(?,?,?,?,?)",
                [(rid, ba, valid, v, "observation") for (ba, valid), v in candidates.items()],
            )
        db.event(
            state,
            run,
            "metar",
            "ok" if not quarantined else "partial",
            dict(stations=batch, observations=len(candidates), quarantined=quarantined),
        )
        count += len(candidates)
        time.sleep(0.5)
    return {
        "observations": count,
        "note": "past observations only; never tomorrow's forecast input",
    }


def run_once(state, sources=("eia930", "hrrr", "ecmwf", "metar")):
    from safegrid.research_policy import require_monitoring_authorization

    require_monitoring_authorization()
    db.init(state)
    run = uuid.uuid4().hex
    meta = metadata()
    db.event(state, run, "collector", "started")
    functions = {
        "eia930": collect_eia,
        "metar": collect_metar,
        "hrrr": lambda s, r, m: collect_weather(s, r, m, "hrrr"),
        "ecmwf": lambda s, r, m: collect_weather(s, r, m, "ecmwf"),
    }
    failures = []
    # Independent networks run concurrently, GRIB decoding is serialized for library safety.
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(functions[s], state, run, meta): s for s in sources}
        for job in as_completed(jobs):
            source = jobs[job]
            try:
                result = job.result()
                partial = bool(result.get("missing_bas"))
                if partial:
                    failures.append(source)
                db.event(state, run, source, "partial" if partial else "complete", result)
            except Exception as exc:
                failures.append(source)
                db.event(state, run, source, "failed", {"error": clean_error(exc)})
    proof = anchor_receipts(state, run)
    if proof is None or proof["status"] != "Passed":
        failures.append("timestamp")
    db.event(
        state,
        run,
        "collector",
        "partial" if failures else "complete",
        {"failed_sources": failures, "anchor_status": proof["status"] if proof else "Unknown"},
    )
    return {
        "run": run,
        "failed_sources": failures,
        "anchor_status": proof["status"] if proof else "Unknown",
    }
