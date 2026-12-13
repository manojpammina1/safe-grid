"""Decision-scoped inference, immutable output sealing and vintage-aware scoring."""

from __future__ import annotations

import json
import uuid
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from . import db
from .config import PROTOCOL, ROOT, metadata
from .core import calendar, canonical, cutoff, file_hash, now, read_object, store, us
from .models import BASE, candidates, load_bundle, loss, predict, quality, selector_features
from .rfc3161 import anchor, save_anchor


def temporal(cal, zone):
    local = cal.tz_convert(zone).tz_localize(None)
    frame = pd.DataFrame({"timestamp": cal})
    for name, values, period in (
        ("hour", local.hour, 24),
        ("dow", local.dayofweek, 7),
        ("month", local.month, 12),
    ):
        frame[name + "_sin"] = np.sin(2 * np.pi * values / period)
        frame[name + "_cos"] = np.cos(2 * np.pi * values / period)
    frame["is_weekend"] = (local.dayofweek >= 5).astype(int)
    holidays = USFederalHolidayCalendar().holidays(local.min().normalize(), local.max().normalize())
    frame["is_holiday"] = local.normalize().isin(holidays).astype(int)
    return frame


def demand_inputs(state, ba, cal, asof_us, upper):
    rows = db.query(
        state,
        """
      SELECT o.*,r.received_us FROM eia_observations o JOIN receipts r ON r.id=o.receipt_id
      WHERE o.ba=? AND o.valid_us BETWEEN ? AND ? AND r.received_us<=?
        AND o.valid_us+7200000000<=?
      ORDER BY r.received_us,o.id
    """,
        (
            ba,
            us(cal.min().to_pydatetime() - timedelta(hours=168)),
            us(cal.max().to_pydatetime() - timedelta(hours=24)),
            asof_us,
            asof_us,
        ),
    )
    # Latest provider observation per exact UTC hour. No nearest lookup or bfill.
    lookup = {r["valid_us"]: r for r in rows}
    columns, used, fallbacks = {}, {}, []
    for lag in (168, 24, 48):
        values = []
        for stamp in cal:
            key = us(stamp.to_pydatetime() - timedelta(hours=lag))
            row = lookup.get(key)
            valid = row is not None and bool(quality([row["value"]], upper)[0])
            if not valid and lag != 168:
                key = us(stamp.to_pydatetime() - timedelta(hours=168))
                row = lookup.get(key)
                valid = row is not None and bool(quality([row["value"]], upper)[0])
                fallbacks.append(
                    dict(
                        target_us=us(stamp.to_pydatetime()),
                        lag=lag,
                        action="exact_weekly" if valid else "unavailable",
                    )
                )
            values.append(row["value"] if valid else np.nan)
            if valid:
                used[row["id"]] = row
        columns[f"demand_lag_{lag}"] = values
    if not np.isfinite(np.array(list(columns.values()))).all():
        raise ValueError("Insufficient safe exact weekly history; forecast skipped")
    # Check raw captured source values for the observations actually used.
    from .collector import eia_period
    from .evidence import verify_receipt

    expected = {}
    for rid in {r["receipt_id"] for r in used.values()}:
        rec = db.query(state, "SELECT * FROM receipts WHERE id=?", (rid,))[0]
        body = json.loads(verify_receipt(state, rec))
        expected[rid] = {
            (item["respondent"], us(eia_period(item["period"]))): float(item["value"])
            for item in body["response"]["data"]
            if item.get("value") is not None
        }
    for row in used.values():
        if expected[row["receipt_id"]].get((ba, row["valid_us"])) != row["value"]:
            raise ValueError("Demand ledger differs from captured source value")
    return columns, list(used.values()), fallbacks


def weather_inputs(state, ba, cal, asof_us, model="hrrr"):
    records = db.query(
        state,
        """
      SELECT r.* FROM receipts r WHERE r.source='weather_extract'
      AND json_extract(r.metadata,'$.model')=? AND r.received_us<=? AND r.issue_us<=?
      ORDER BY r.issue_us DESC,r.received_us DESC LIMIT 20
    """,
        (model, asof_us, asof_us),
    )
    result, issues = [], set()
    for rec in records:
        if rec["issue_us"] in issues:
            continue
        rows = db.query(
            state,
            "SELECT valid_us,temp_f FROM weather_points WHERE receipt_id=? AND ba=? "
            "AND kind='forecast' ORDER BY valid_us",
            (rec["id"], ba),
        )
        lookup = {r["valid_us"]: r["temp_f"] for r in rows}
        values = np.array([lookup.get(us(t.to_pydatetime()), np.nan) for t in cal])
        if np.isfinite(values).all():
            # Verify the extracted source bytes, rather than trusting mutable DB values.
            from .evidence import verify_receipt

            original = json.loads(verify_receipt(state, rec))
            expected = {(r["ba"], r["valid_us"]): r["temp_f"] for r in original}
            if any(
                expected.get((ba, us(t.to_pydatetime()))) != float(v) for t, v in zip(cal, values)
            ):
                raise ValueError("Weather ledger differs from captured evidence")
            result.append((rec, values))
            issues.add(rec["issue_us"])
        if len(result) == 2:
            break
    return result


def input_proofs(state, receipts, deadline):
    from .evidence import verify_anchor

    proofs = []
    verified = {}
    for rid in sorted(set(receipts)):
        rows = db.query(
            state,
            """SELECT a.* FROM anchors a JOIN anchor_members m ON m.anchor_id=a.id
            WHERE m.receipt_id=? AND a.status='Passed'
            ORDER BY (a.upper_us IS NULL), a.completed_us""",
            (rid,),
        )
        rec_sha = db.query(state, "SELECT manifest_sha FROM receipts WHERE id=?", (rid,))[0][
            "manifest_sha"
        ]
        chosen_row = None
        chosen_ver = None
        for candidate in rows:
            if candidate["id"] not in verified:
                verified[candidate["id"]] = verify_anchor(state, candidate)
            ver = verified[candidate["id"]]
            if ver.get("status") != "Passed":
                continue
            tok_gen = ver.get("gen_us")
            tok_upper = ver.get("upper_us")
            if tok_gen is None or tok_gen > deadline:
                continue
            if tok_upper is not None and tok_upper > deadline:
                continue
            batch = json.loads(
                read_object(state, candidate["manifest_sha"], candidate["manifest_path"])
            )
            if {"id": rid, "manifest_sha": rec_sha} not in batch.get("members", []):
                continue
            if tok_upper is not None:
                chosen_row, chosen_ver = candidate, ver
                break
            if chosen_row is None:
                chosen_row, chosen_ver = candidate, ver
        tok_upper = chosen_ver.get("upper_us") if chosen_ver else None
        proofs.append(
            dict(
                receipt_id=rid,
                anchor_id=chosen_row["id"] if chosen_row else None,
                integrity="Passed" if chosen_row else "Unknown",
                independent_deadline="Passed"
                if chosen_row and tok_upper is not None and tok_upper <= deadline
                else "Unknown",
            )
        )
    return proofs


def run_forecast(state, ba, target, preview=True, clock=now):
    from safegrid.research_policy import require_monitoring_authorization

    require_monitoring_authorization()
    started = clock()
    meta = metadata()[ba]
    zone = meta["timezone"]
    cal = calendar(target, zone)
    limit = cutoff(target, zone)
    if not preview and started >= limit:
        raise ValueError("Deadline passed: late runs cannot become official")
    asof_us = min(us(started), us(limit))
    artifact, release = load_bundle(state)
    frame = temporal(cal, zone)
    columns, observations, fallback = demand_inputs(
        state, ba, cal, asof_us, artifact["bas"][ba]["upper"]
    )
    for k, values in columns.items():
        frame[k] = values
    weather = weather_inputs(state, ba, cal, asof_us)
    none = predict(artifact, ba, frame)
    fresh = predict(artifact, ba, frame, weather[0][1]) if weather else None
    cached = predict(artifact, ba, frame, weather[1][1]) if len(weather) > 1 else None
    bank = candidates(fresh, cached, none)
    selector_reason = "all five candidate actions available"
    if len(bank) == 5:
        index = (
            artifact["selector"]
            .predict(selector_features(bank, frame, artifact["bas"][ba]["scale"])[None])[0]
            .argmin()
        )
        selected = list(bank)[index]
        bank["ExtraTrees-selector"] = bank[selected].copy()
        selector_reason = "selected " + selected
    else:
        selector_reason = "Unknown: missing candidate; selector not evaluated"
    receipts = [o["receipt_id"] for o in observations] + [w[0]["id"] for w in weather]
    # Every EIA feature value is bound to its exact source observation and receipt.
    proof = input_proofs(state, receipts, asof_us)
    output = [
        {"policy": k, "valid_us": us(t.to_pydatetime()), "prediction_mw": float(v)}
        for k, values in bank.items()
        for t, v in zip(cal, values)
    ]
    computed = clock()
    manifest = dict(
        type="forecast_v2",
        ba=ba,
        target=target,
        expected_hours=len(cal),
        mode="Preview" if preview else "engineering_official_attempt",
        asof_us=asof_us,
        cutoff_us=us(limit),
        started_us=us(started),
        computed_us=us(computed),
        output=output,
        missing_policies=sorted(
            set(
                ["Fresh", "Cached", "No-weather", "Hedge", "Robust-envelope", "ExtraTrees-selector"]
            )
            - set(bank)
        ),
        feature_matrix=frame[BASE].to_dict(orient="list"),
        demand_observations=observations,
        weather=[
            dict(receipt=w[0]["id"], temperatures_f=w[1].tolist(), issue_us=w[0]["issue_us"])
            for w in weather
        ],
        input_proofs=proof,
        fallback=fallback,
        selector_reason=selector_reason,
        protocol_sha=file_hash(PROTOCOL),
        evaluation_protocol_sha256=(
            file_hash(ROOT / "configs/evaluation_protocol_v1.json")
            if (ROOT / "configs/evaluation_protocol_v1.json").is_file()
            else None
        ),
        bundle_sha=release["bundle_sha256"],
        code_sha=file_hash(__file__),
        deadline_caveat=(
            "TSA accuracy unspecified means independent deadline Unknown; local clock is trusted"
        ),
        research_status="ENGINEERING_DEVELOPMENT; not a confirmatory holdout",
    )
    msha, mpath = store(state, canonical(manifest))
    result = anchor(state, msha, mpath)
    save_anchor(state, result)
    completed = clock()
    late = (
        completed >= limit
        or computed >= limit
        or (result.get("gen_us") is not None and result["gen_us"] > us(limit))
        or (result.get("upper_us") is not None and result["upper_us"] > us(limit))
    )
    integrity_ok = result["status"] == "Passed" and all(p["integrity"] == "Passed" for p in proof)
    # Sealed means integrity-sealed under the trusted-collector clock assumption.
    # Independent deadline status remains separately Unknown without signed accuracy.
    status = (
        "Preview" if preview else ("Late" if late else "Sealed" if integrity_ok else "Unsealed")
    )
    identifier = uuid.uuid4().hex
    with db.connect(state) as conn:
        conn.execute(
            "INSERT INTO forecast_runs VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                identifier,
                ba,
                target,
                us(limit),
                us(started),
                us(completed),
                status,
                manifest["protocol_sha"],
                release["bundle_sha256"],
                msha,
                mpath,
                result["id"],
            ),
        )
        conn.executemany(
            "INSERT INTO forecast_values VALUES(?,?,?,?,?)",
            [
                (
                    identifier,
                    r["policy"],
                    r["valid_us"],
                    r["prediction_mw"],
                    selector_reason
                    if r["policy"] == "ExtraTrees-selector"
                    else "candidate available; no hidden weather fill",
                )
                for r in output
            ],
        )
    return dict(
        id=identifier,
        ba=ba,
        target=target,
        status=status,
        hours=len(cal),
        policies=list(bank),
        timestamp=result["status"],
        independent_deadline="Passed"
        if result.get("upper_us")
        and result["upper_us"] <= us(limit)
        and all(p["independent_deadline"] == "Passed" for p in proof)
        else "Unknown",
    )


def dispatch(state):
    from safegrid.research_policy import require_monitoring_authorization

    require_monitoring_authorization()
    completed, failed = [], []
    for ba, meta in metadata().items():
        local = now().astimezone(ZoneInfo(meta["timezone"]))
        hhmm = local.strftime("%H:%M")
        # Explicit missed-run evidence, including a workstation waking after midnight.
        missed_target = (
            (local.date() + timedelta(days=1)).isoformat()
            if hhmm >= "23:55"
            else local.date().isoformat()
        )
        if hhmm >= "23:55" or hhmm < "00:15":
            official = db.query(
                state,
                "SELECT id FROM forecast_runs WHERE ba=? AND target=? AND status='Sealed'",
                (ba, missed_target),
            )
            logged = db.query(
                state,
                "SELECT id FROM events WHERE source=? AND status='missed_deadline' "
                "AND json_extract(detail,'$.target')=? LIMIT 1",
                (ba, missed_target),
            )
            if not official and not logged:
                db.event(state, "dispatcher", ba, "missed_deadline", {"target": missed_target})
        if not "23:40" <= hhmm <= "23:50":
            continue
        target = (local.date() + timedelta(days=1)).isoformat()
        exists = db.query(
            state,
            "SELECT id FROM forecast_runs WHERE ba=? AND target=? AND status='Sealed'",
            (ba, target),
        )
        if exists:
            continue
        try:
            completed.append(run_forecast(state, ba, target, preview=False))
        except Exception as exc:
            failed.append({"ba": ba, "reason": type(exc).__name__})
            db.event(state, "dispatcher", ba, "forecast_failed", {"reason": type(exc).__name__})
    return {"completed": completed, "failed": failed}


def score(state, run_id, maturity=72, at=None):
    from safegrid.research_policy import require_monitoring_authorization

    require_monitoring_authorization()
    at = at or now()
    run = db.query(state, "SELECT * FROM forecast_runs WHERE id=?", (run_id,))[0]
    # Only V2 live engineering records are accepted, never historical research targets.
    meta = metadata()[run["ba"]]
    cal = calendar(run["target"], meta["timezone"])
    end = cal[-1].to_pydatetime() + timedelta(hours=1)
    freeze = min(at, end + timedelta(hours=maturity)) if maturity >= 0 else at
    if at < end or (maturity >= 0 and at < end + timedelta(hours=maturity)):
        raise ValueError("Label maturity window has not elapsed")
    rows = db.query(
        state,
        """SELECT o.*,r.received_us FROM eia_observations o
        JOIN receipts r ON r.id=o.receipt_id WHERE ba=? AND valid_us BETWEEN ? AND ?
        AND r.received_us<=? ORDER BY r.received_us,o.id""",
        (run["ba"], us(cal[0].to_pydatetime()), us(cal[-1].to_pydatetime()), us(freeze)),
    )
    lookup = {}
    for row in rows:
        if maturity == 0:
            lookup.setdefault(row["valid_us"], row)
        else:
            lookup[row["valid_us"]] = row
    artifact, release = load_bundle(state)
    if release["bundle_sha256"] != run["bundle_sha"]:
        raise ValueError("Scoring requires the forecast's original model/QC release")
    upper = artifact["bas"][run["ba"]]["upper"]
    lookup = {k: v for k, v in lookup.items() if quality([v["value"]], upper)[0]}
    pred = db.query(
        state, "SELECT * FROM forecast_values WHERE run_id=? ORDER BY policy,valid_us", (run_id,)
    )
    policies = sorted({p["policy"] for p in pred})
    common = set(lookup)
    for policy in policies:
        common &= {p["valid_us"] for p in pred if p["policy"] == policy}
    summary = {}
    for policy in policies:
        values = [p for p in pred if p["policy"] == policy and p["valid_us"] in common]
        if values:
            actual = np.array([lookup[p["valid_us"]]["value"] for p in values])
            forecast = np.array([p["prediction"] for p in values])
            summary[policy] = dict(
                mae_mw=float(np.mean(abs(actual - forecast))),
                asymmetric_forecast_loss_5=float(loss(actual, forecast).sum()),
            )
    manifest = dict(
        run_id=run_id,
        label_asof_us=us(freeze),
        maturity_hours=maturity,
        status="Complete" if len(common) == len(cal) else "Partial — no daily ranking",
        matched_hours=len(common),
        expected_hours=len(cal),
        labels=[lookup[k] for k in sorted(common)],
        summary=summary,
        units="weighted MW-h proxy, not dollars or actual grid dispatch cost",
        label_status="provisional provider observations; maturity is not final truth",
        label_quality_upper_mw=upper,
        label_quality_bundle_sha=release["bundle_sha256"],
    )
    sha, path = store(state, canonical(manifest))
    with db.connect(state) as conn:
        conn.execute(
            "INSERT INTO score_runs VALUES(?,?,?,?,?,?,?,?,?)",
            (
                uuid.uuid4().hex,
                run_id,
                us(freeze),
                maturity,
                len(common),
                len(cal),
                sha,
                path,
                canonical(manifest).decode(),
            ),
        )
    return manifest
