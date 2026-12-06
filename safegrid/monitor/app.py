"""Local-only advisor dashboard; read-only, bounded and safe with missing data."""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from safegrid.monitor import db
from safegrid.monitor.config import ROOT, STATE, metadata, settings
from safegrid.monitor.core import calendar, cutoff, dt, now, us
from safegrid.monitor.forecast import weather_inputs
from safegrid.monitor.models import candidates, load_bundle, loss, predict
from safegrid.monitor.replay import disagreement, temperature_attack


def frame(sql, args=()):
    try:
        return pd.DataFrame(db.query(STATE, sql, args))
    except (OSError, sqlite3.Error):
        return pd.DataFrame()


def times(data, columns):
    result = data.copy()
    for col in columns:
        if col in result:
            result[col.replace("_us", "_UTC")] = pd.to_datetime(
                result.pop(col), unit="us", utc=True
            )
    return result


def main():
    st.set_page_config(page_title="SAFE-GRID | Input integrity", page_icon="🛡️", layout="wide")
    st.title("SAFE-GRID · Shadow Monitor V2")
    st.caption("Manoj Pammina · Cybersecurity PhD scoping prototype · Local observation only")
    st.info(
        "Research question: can evidence about an input help us choose a safer forecast? "
        "This dashboard is the measurement platform. A better cybersecurity defense has not yet been demonstrated."
    )
    meta = metadata()
    side = st.sidebar
    side.header("One decision at a time")
    ba = side.selectbox("Operating region (BA)", list(meta), index=list(meta).index("DUK"))
    zone = meta[ba]["timezone"]
    target = side.date_input(
        "Target day", value=now().astimezone(ZoneInfo(zone)).date() + timedelta(days=1)
    ).isoformat()
    cal = calendar(target, zone)
    limit = cutoff(target, zone)
    asof = min(now(), limit)
    side.write(f"Time zone: {zone}")
    side.write(f"Target day: {len(cal)} hours")
    side.write(
        f"Decision cutoff: {limit.astimezone(__import__('zoneinfo').ZoneInfo(zone)):%Y-%m-%d %H:%M %Z}"
    )
    side.caption(
        "DST is handled using distinct UTC instants. Historical as-of views show only what this V2 collector actually captured."
    )
    tabs = st.tabs(
        [
            "1 · Start here",
            "2 · Evidence",
            "3 · Data health",
            "4 · Forecasts",
            "5 · Shadow lab",
            "6 · Learn & explain",
        ]
    )
    with tabs[0]:
        st.subheader("What is ready, and what is still unknown?")
        schema = frame("SELECT version FROM schema_info")
        runs = frame(
            "SELECT * FROM forecast_runs WHERE ba=? ORDER BY completed_us DESC LIMIT 30", (ba,)
        )
        proof = frame("SELECT status,count(*) AS count FROM anchors GROUP BY status")
        a, b, c = st.columns(3)
        a.metric("Database", "V2 ready" if not schema.empty else "Not initialized / unavailable")
        b.metric(
            "Development models",
            "40 fitted" if (STATE / "models/release.json").exists() else "Missing",
        )
        c.metric("Forecast records for this BA", len(runs))
        st.write(
            "**Operating mode:** engineering development. No grid commands, no live attack injection, no formal dissertation holdout started."
        )
        if not proof.empty:
            st.dataframe(proof, hide_index=True)
        st.warning(
            "Passed means a real timestamp signature, chain, imprint and nonce verified. "
            "It does not prove the weather or demand is true. FreeTSA currently omits signed accuracy: "
            "independent deadline precision is Unknown. On-time status therefore also depends on the trusted collector clock. "
            "Certificate revocation is not checked in V2."
        )
        events = frame(
            "SELECT * FROM events WHERE source IN ('collector','eia930','hrrr','ecmwf','metar') "
            "ORDER BY at_us DESC LIMIT 60"
        )
        if events.empty:
            st.warning("No recent V2 collection. The demo remains usable without live data.")
        else:
            latest = int(events.at_us.max())
            age = (us(now()) - latest) / 3_600_000_000
            if age > 2.5:
                st.warning(
                    f"Collector evidence is {age:.1f} hours old. Check the scheduled task and network."
                )
            with st.expander("Collection details and troubleshooting"):
                st.dataframe(times(events, ["at_us"]), hide_index=True)
        size = (
            sum(p.stat().st_size for p in STATE.rglob("*") if p.is_file()) if STATE.exists() else 0
        )
        st.caption(
            f"Current local state: {size / 2**30:.3f} GiB. No monthly growth promise; no automatic deletion. "
            "Content hashes deduplicate unchanged weather fields."
        )
        if size > settings()["storage_warning_gib"] * 2**30:
            st.warning(
                "Storage warning threshold reached. Archive and verify a backup before any manual cleanup."
            )
    with tabs[1]:
        st.subheader("Evidence for the selected target day")
        st.write(f"Only receipts at or before **{asof.isoformat()}** are eligible in this view.")
        timeline = frame(
            "SELECT id,source,issue_us,received_us,payload_sha,metadata FROM receipts "
            "WHERE received_us BETWEEN ? AND ? AND source IN ('eia930','metar','weather_extract') "
            "ORDER BY received_us DESC LIMIT 150",
            (us(asof - timedelta(hours=24)), us(asof)),
        )
        if not timeline.empty:
            timeline = timeline.loc[
                timeline.apply(
                    lambda r: (
                        r.source != "eia930"
                        or json.loads(r.metadata).get("params", {}).get("facets[respondent][]")
                        == ba
                    ),
                    axis=1,
                )
            ]
            timeline["source"] = timeline.apply(
                lambda r: json.loads(r.metadata).get("model", r.source), axis=1
            )
        st.dataframe(
            times(
                timeline.drop(columns=["metadata"], errors="ignore"), ["issue_us", "received_us"]
            ),
            hide_index=True,
        )
        st.caption(
            "Blank issue time = provider publication time UNKNOWN. An HTTP Last-Modified header is metadata, not a cryptographic receipt."
        )
        try:
            hrrr = weather_inputs(STATE, ba, cal, us(asof), "hrrr")
            ifs = weather_inputs(STATE, ba, cal, us(asof), "ecmwf")
        except (OSError, ValueError, sqlite3.Error):
            hrrr, ifs = [], []
            st.error("Weather evidence unavailable or failed its consistency check.")
        chart = pd.DataFrame(index=cal)
        for label, source in (("HRRR", hrrr), ("ECMWF IFS", ifs)):
            if source:
                chart[label + " °C"] = (source[0][1] - 32) / 1.8
                st.caption(
                    f"{label}: issue {dt(source[0][0]['issue_us']).isoformat()}, receipt {source[0][0]['id'][:12]}"
                )
        if len(chart.columns):
            st.line_chart(chart)
        first = list(zip(cal, hrrr[0][1])) if hrrr else []
        second = list(zip(cal, ifs[0][1])) if ifs else []
        comparison = disagreement(first, second, len(cal))
        a, b, c = st.columns(3)
        a.metric("Compared forecast hours", f"{comparison['matched_hours']}/{len(cal)}")
        b.metric(
            "Disagreement above 2°C",
            "Unknown"
            if comparison["over_2c_hours"] is None
            else f"{comparison['over_2c_hours']} hours",
        )
        c.metric(
            "Largest temperature difference",
            "Unknown"
            if not comparison["matched_hours"]
            else f"{comparison['max_absolute_c']:.2f}°C",
        )
        st.caption("Comparison coverage: " + comparison["status"])
        st.caption(
            "A 2°C difference is a descriptive threshold, not an attack detector. Different producers can share observations and errors. "
            "One station represents each BA; large-area weather remains a limitation."
        )
        past = frame(
            "SELECT w.valid_us,w.temp_f,r.received_us FROM weather_points w JOIN receipts r "
            "ON r.id=w.receipt_id WHERE w.ba=? AND w.kind='observation' AND r.received_us<=? "
            "AND w.valid_us BETWEEN ? AND ? ORDER BY w.valid_us DESC LIMIT 60",
            (ba, us(asof), us(asof - timedelta(hours=24)), us(asof)),
        )
        st.write("**METAR: past measured weather only**")
        st.dataframe(times(past, ["valid_us", "received_us"]), hide_index=True)
        st.caption(
            "These observations do not enter tomorrow's model. Tomorrow's observations may be used later for verification, with their own receipt times."
        )
    with tabs[2]:
        st.subheader("Provider revisions and quality checks are different things")
        revisions = frame(
            """WITH v AS (
          SELECT o.valid_us,o.value,r.received_us,o.id,
            LAG(o.value) OVER(PARTITION BY o.valid_us ORDER BY r.received_us,o.id) AS previous,
            ROW_NUMBER() OVER(PARTITION BY o.valid_us ORDER BY r.received_us,o.id) AS n
          FROM eia_observations o JOIN receipts r ON r.id=o.receipt_id
          WHERE o.ba=? AND r.received_us>=?)
          SELECT * FROM v WHERE n>1 AND value IS NOT previous ORDER BY received_us DESC LIMIT 100""",
            (ba, us(now() - timedelta(days=14))),
        )
        if revisions.empty:
            st.info(
                "No observed value revisions in the bounded 14-day window, or not enough repeated captures yet."
            )
        else:
            st.dataframe(times(revisions, ["valid_us", "received_us"]), hide_index=True)
        recent = frame(
            """SELECT o.valid_us,o.value,r.received_us FROM eia_observations o
          JOIN receipts r ON r.id=o.receipt_id WHERE o.ba=? AND r.received_us>=?
          ORDER BY r.received_us DESC,o.valid_us DESC LIMIT 192""",
            (ba, us(now() - timedelta(days=2))),
        )
        if not recent.empty:
            try:
                artifact, _ = load_bundle(STATE)
                upper = artifact["bas"][ba]["upper"]
                recent["quality"] = np.where(
                    (recent.value > 0) & (recent.value <= upper),
                    "Within heuristic range",
                    "Flag / missing",
                )
                st.caption(
                    f"Frozen upper screening threshold: {upper:,.0f} MW, derived only from training data. This is not a physical capacity limit."
                )
            except (OSError, ValueError):
                recent["quality"] = "Unknown — model release missing"
            st.dataframe(times(recent, ["valid_us", "received_us"]), hide_index=True)
        st.write(
            "Raw values are preserved. Changed local QC rules never count as provider revisions. "
            "A spike may be a reporting error, a unit problem, or a malicious change; this monitor cannot infer the cause."
        )
    with tabs[3]:
        st.subheader("One frozen run, six comparison policies")
        runs = frame(
            "SELECT * FROM forecast_runs WHERE ba=? AND target=? ORDER BY completed_us DESC LIMIT 30",
            (ba, target),
        )
        if runs.empty:
            st.info(
                "No V2 forecasts for this BA and target day. A development preview can be generated from the launcher; missing history is reported explicitly."
            )
        else:
            labels = {
                r.id: f"{r.status} · {dt(r.completed_us):%H:%M UTC} · {r.id[:10]}"
                for r in runs.itertuples()
            }
            selected = st.selectbox("Forecast run", list(labels), format_func=labels.get)
            run = runs.loc[runs.id == selected].iloc[0]
            values = frame(
                "SELECT policy,valid_us,prediction FROM forecast_values WHERE run_id=?", (selected,)
            )
            if not values.empty:
                st.caption(
                    f"Available policies: {values.policy.nunique()}/6. "
                    "Missing policies are not silently replaced or scored."
                )
                values["UTC"] = pd.to_datetime(values.valid_us, unit="us", utc=True)
                st.line_chart(
                    values.pivot(index="UTC", columns="policy", values="prediction"),
                    y_label="Demand forecast (MW)",
                )
            st.write(f"**Status:** {run.status} · completed {dt(run.completed_us).isoformat()}")
            st.caption(
                "Preview is never an official midnight forecast. Sealed means integrity-sealed under the trusted collector clock; independent timing precision can remain Unknown."
            )
            scores = frame(
                "SELECT * FROM score_runs WHERE run_id=? ORDER BY asof_us DESC LIMIT 12",
                (selected,),
            )
            if scores.empty:
                st.info(
                    "Actual demand labels are not mature yet, or have not been captured. No future score is shown."
                )
            for record in scores.to_dict("records"):
                summary = json.loads(record["summary"])
                st.write(
                    f"Labels at +{record['maturity_hours']}h: {summary['status']} · {record['matched_hours']}/{record['expected_hours']} matched hours"
                )
                st.dataframe(pd.DataFrame(summary["summary"]).T)
            st.caption(
                "Asymmetric Forecast-Loss Proxy (5:1) uses weighted forecast errors. It is not a dollar cost, reserve requirement or RTS-GMLC dispatch result. Label revisions remain visible."
            )
    with tabs[4]:
        st.subheader("Isolated shadow experiments")
        st.write(
            "Attack controls below modify arrays in memory only. They never change captured evidence or saved forecasts."
        )
        scenario = st.selectbox("Simulated fault", ["fresh_neg2", "persistent_neg2", "withheld"])
        st.caption(
            "−2°C is applied only at local hours 12–20 inclusive. Persistent affects both fresh and cached runs. A simulation is not a verified attack in public data."
        )
        if st.button("Compare shadow forecast curves"):
            try:
                from safegrid.monitor.forecast import demand_inputs, temporal

                artifact, _ = load_bundle(STATE)
                base = temporal(cal, zone)
                cols, _, _ = demand_inputs(STATE, ba, cal, us(asof), artifact["bas"][ba]["upper"])
                for key, value in cols.items():
                    base[key] = value
                weather = weather_inputs(STATE, ba, cal, us(asof))
                fresh = cached = None
                hours = cal.tz_convert(zone).hour
                if weather and scenario != "withheld":
                    fresh = predict(
                        artifact, ba, base, temperature_attack(weather[0][1], hours, scenario)
                    )
                if len(weather) > 1:
                    cached = predict(
                        artifact,
                        ba,
                        base,
                        temperature_attack(weather[1][1], hours, scenario, cached=True),
                    )
                bank = candidates(fresh, cached, predict(artifact, ba, base))
                st.line_chart(pd.DataFrame(bank, index=cal), y_label="Demand forecast (MW)")
                st.info(
                    "Tomorrow's actual load is not known. This chart shows forecast movement, not realized savings."
                )
            except (OSError, ValueError, sqlite3.Error) as exc:
                st.warning(
                    f"Shadow comparison unavailable: {type(exc).__name__}. Collect sufficient exact history first."
                )
        with st.expander("Historical approved exploratory replay — separate models and evidence"):
            st.caption(
                "Previously exposed development/pilot days only. These results are not the new V2 model release or a prospective holdout."
            )
            if st.checkbox("Load archived replay assets"):
                try:
                    directory = ROOT / "outputs/dissertation_pre_meeting_v1"
                    idx = pd.read_parquet(directory / "action_bank_index.parquet")
                    days = sorted(
                        idx.loc[
                            (idx.ba_id == ba) & (idx.scenario == scenario), "local_day"
                        ].unique()
                    )
                    if not days:
                        st.info("No archived replay for this selection.")
                    else:
                        day = st.selectbox("Archived target day", days)
                        match = idx.index[
                            (idx.ba_id == ba) & (idx.scenario == scenario) & (idx.local_day == day)
                        ][0]
                        with np.load(directory / "action_bank.npz") as bank:
                            actual = bank["actuals"][match]
                            curves, summaries = {"Actual": actual}, []
                            for label, key in (
                                ("Fresh", "policy_always_fresh"),
                                ("Cached", "policy_always_cached"),
                                ("ExtraTrees", "policy_equal_information_selector"),
                                ("Coupled gate", "policy_coupled_gate"),
                                ("Robust envelope", "policy_provenance_blind_robust"),
                            ):
                                curve = bank["banks"][match, int(bank[key][match])]
                                curves[label] = curve
                                summaries.append(
                                    {
                                        "policy": label,
                                        "5:1 loss proxy (weighted MW-h)": float(
                                            loss(actual, curve).sum()
                                        ),
                                    }
                                )
                        st.line_chart(pd.DataFrame(curves), y_label="Load (MW)")
                        st.dataframe(pd.DataFrame(summaries), hide_index=True)
                        uc = pd.read_parquet(
                            directory / "uc_daily_refined.parquet",
                            filters=[
                                ("ba_id", "==", ba),
                                ("local_day", "==", str(day)),
                                ("scenario", "==", scenario),
                            ],
                        )
                        st.write(
                            "**RTS-GMLC Simulated Scheduling Cost — selected BA/day/scenario**"
                        )
                        if uc.empty:
                            st.info("No unit-commitment benchmark for this exact selection.")
                        else:
                            st.dataframe(
                                uc[
                                    [
                                        "policy",
                                        "realized_objective",
                                        "realized_gap_fraction",
                                        "scale_factor",
                                    ]
                                ],
                                hide_index=True,
                            )
                        st.caption(
                            "Scaled 73-unit single-bus benchmark, not actual BA dispatch or observed outages. The full scheduling sample is 340 BA-days over 18 calendar dates."
                        )
                except (OSError, ValueError, KeyError, IndexError):
                    st.warning(
                        "Historical replay assets are unavailable. Live tabs and the teaching guide remain usable."
                    )
    with tabs[5]:
        st.subheader("Explain it with a computer-science analogy")
        st.write(
            "Think of the grid as a data center. Electricity demand is incoming work; generators are servers. "
            "The operator must arrange enough running servers before tomorrow's work arrives."
        )
        terms = [
            (
                "BA — balancing authority",
                "An operating team/region that keeps electricity supply and demand balanced. Similar to a regional load balancer; not a state or a single utility customer.",
            ),
            (
                "MW — power",
                "How fast electricity is being used right now. Like a network's transfer rate.",
            ),
            (
                "MWh — energy",
                "How much electricity is used over time. Like total bytes transferred. 100 MW for one hour is 100 MWh.",
            ),
            (
                "Day-ahead demand forecast",
                "Tomorrow's workload estimate made tonight. Only information available before tonight's cutoff is allowed.",
            ),
            (
                "Unit commitment",
                "Decide which generators should be started ahead of time, like booting slow servers before demand arrives.",
            ),
            (
                "Dispatch",
                "Choose each running generator's output, like assigning work to available servers.",
            ),
            (
                "Ramp limit",
                "A generator cannot instantly jump to any output, just as a service cannot always scale instantly.",
            ),
            (
                "Reserve",
                "Spare capacity available if something goes wrong. It does not necessarily mean a battery.",
            ),
            (
                "Weather forecast vs METAR",
                "HRRR/IFS predict future weather. METAR reports weather already measured at an airport. Tomorrow's observation is not tonight's input.",
            ),
            (
                "Provenance",
                "The input's audit trail: which bytes, from which version, received when, and used in which decision.",
            ),
            (
                "Hash and timestamp",
                "A hash is a file fingerprint; a verified TSA token anchors that fingerprint in time. Neither proves the reported value is true.",
            ),
            (
                "Shadow mode",
                "Observe and test copied data without controlling the real grid. Similar to testing a service on mirrored traffic.",
            ),
        ]
        for title, explanation in terms:
            with st.expander(title):
                st.write(explanation)
        st.write(
            "**5:1 loss example:** actual demand is 100 MW. Predict 90 → 10 MW short × 5 = 50 weighted units. "
            "Predict 110 → 10 MW extra × 1 = 10 weighted units. These are not dollars."
        )
        st.write(
            "**Six policies:** Fresh uses the newest complete HRRR run; Cached uses the previous complete run; "
            "No-weather uses only calendar and past demand; Hedge averages Cached and No-weather; "
            "Robust envelope takes the highest candidate forecast each hour; ExtraTrees learns a simple action selector from 2024 data. "
            "Higher forecasts can reduce shortages while increasing excess-supply penalties."
        )
        st.write(
            "**Advisor walkthrough (10 minutes):** 1) problem and honest scope; 2) one BA and cutoff; "
            "3) evidence and missing-proof status; 4) revisions versus QC; 5) six frozen comparisons; "
            "6) shadow experiment; 7) ask whether a new defense can beat these simple baselines."
        )
        st.warning(
            "What remains research: a defense that reliably beats matched-information baselines, "
            "a preregistered fresh evaluation, richer spatial weather, and power-systems validation. "
            "Professor Wang's supervision, funding and a power-systems co-advisor are unconfirmed."
        )


if __name__ == "__main__":
    main()
