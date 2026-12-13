"""Adversarial acceptance checks for the live engineering monitor."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from asn1crypto import tsp

from safegrid.monitor import db
from safegrid.monitor.collector import eia_period, receipt, required_leads
from safegrid.monitor.core import calendar, canonical, cutoff, digest, read_object, store, us
from safegrid.monitor.forecast import demand_inputs
from safegrid.monitor.models import align_lags, candidates, loss, quality, weather_features
from safegrid.monitor.replay import disagreement, temperature_attack
from safegrid.monitor.rfc3161 import build_timestamp_req, verify

UTC = timezone.utc


@pytest.fixture
def state(tmp_path):
    db.init(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    "zone,day,n",
    [
        ("America/New_York", "2024-03-10", 23),
        ("America/New_York", "2024-11-03", 25),
        ("America/Los_Angeles", "2024-03-10", 23),
        ("America/Los_Angeles", "2024-11-03", 25),
        ("America/Phoenix", "2024-03-10", 24),
        ("America/Phoenix", "2024-11-03", 24),
    ],
)
def test_dst_calendar(zone, day, n):
    cal = calendar(day, zone)
    assert len(cal) == n and cal.is_unique
    assert all(cal[1:] - cal[:-1] == pd.Timedelta(hours=1))


def test_cutoff_utc_crossing():
    assert cutoff("2024-11-04", "America/Los_Angeles") == datetime(2024, 11, 4, 7, 55, tzinfo=UTC)


def test_naive_time_forbidden():
    with pytest.raises(ValueError):
        us(datetime(2024, 1, 1))


def test_eia_end_hour_is_start_minus_one():
    assert eia_period("2024-01-01T00") == datetime(2023, 12, 31, 23, tzinfo=UTC)


@pytest.mark.parametrize("hex_data", ["300a30030201000403424144", "30053003020102", "00", ""])
def test_bad_or_rejected_timestamps_never_pass(tmp_path, hex_data):
    result = verify(build_timestamp_req("00" * 32), bytes.fromhex(hex_data), work=tmp_path)
    assert result["status"] == "Failed"


def test_der_nonce_and_imprint():
    raw = build_timestamp_req("ab" * 32, nonce=12345)
    req = tsp.TimeStampReq.load(raw, strict=True)
    assert req["nonce"].native == 12345
    assert req["message_imprint"]["hashed_message"].native == bytes.fromhex("ab" * 32)
    assert req["cert_req"].native is True
    assert build_timestamp_req("ab" * 32) != build_timestamp_req("ab" * 32)


def test_wrong_digest_length_rejected():
    with pytest.raises(ValueError):
        build_timestamp_req("00" * 31)


def test_store_round_trip_and_tamper(state):
    sha, path = store(state, b"raw response bytes")
    assert sha == digest(b"raw response bytes")
    assert read_object(state, sha, path) == b"raw response bytes"
    with pytest.raises(ValueError):
        read_object(state, "00" * 32, path)


def test_private_payload_not_plaintext(state):
    sha, path = store(state, b"secret-api-value", private=True)
    assert b"secret-api-value" not in (state / path).read_bytes()
    assert read_object(state, sha, path) == b"secret-api-value"


@pytest.mark.parametrize("table", db.TABLES)
def test_all_tables_have_append_only_guards(state, table):
    with db.connect(state) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        assert table + "_update" in names and table + "_delete" in names


def test_no_schema_overwrite(state):
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect(state) as conn:
            conn.execute("UPDATE schema_info SET version=3")


def test_fk_enforced(state):
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect(state) as conn:
            conn.execute(
                (
                    "INSERT INTO weather_points(receipt_id,ba,valid_us,temp_f,kind) "
                    "VALUES('missing','DUK',1,70,'forecast')"
                )
            )


def test_readonly_connection_cannot_write(state):
    with db.connect(state, readonly=True) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(
                "INSERT INTO events(run_id,at_us,source,status,detail) VALUES('r',1,'s','ok','{}')"
            )


def test_receipts_cannot_replace(state):
    rid = receipt(state, "run", "test", b"data", {})
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect(state) as conn:
            conn.execute("UPDATE receipts SET received_us=0 WHERE id=?", (rid,))


def test_reversion_preserved_and_same_value_not_revision(state):
    for value in (100, 110, 100, 100):
        rid = receipt(state, "r", "eia930", canonical({"value": value}), {})
        with db.connect(state) as conn:
            conn.execute(
                (
                    "INSERT INTO "
                    "eia_observations(receipt_id,ba,valid_us,value,provider_type) "
                    "VALUES(?, 'DUK',1,?,'D')"
                ),
                (rid, value),
            )
    rows = db.query(
        state, "SELECT value,LAG(value) OVER(ORDER BY id) previous FROM eia_observations"
    )
    assert len(rows) == 4
    assert sum(r["previous"] is not None and r["value"] != r["previous"] for r in rows) == 2


def test_weather_leads_include_western_evening():
    issue = datetime(2024, 1, 1, 12, tzinfo=UTC)
    leads = required_leads(issue, {"BPAT": calendar("2024-01-02", "America/Los_Angeles")})
    assert 43 in leads


def test_early_leads_not_dropped():
    issue = datetime(2024, 1, 2, tzinfo=UTC)
    assert 5 in required_leads(issue, {"DUK": calendar("2024-01-02", "America/New_York")})


def test_horizon_extrapolation_forbidden():
    with pytest.raises(ValueError):
        required_leads(
            datetime(2024, 1, 1, tzinfo=UTC),
            {"BPAT": calendar("2024-01-03", "America/Los_Angeles")},
        )


def test_one_weather_hour_never_becomes_full_day(state):
    from safegrid.monitor.forecast import weather_inputs

    at = datetime(2024, 1, 1, tzinfo=UTC)
    points = [dict(ba="DUK", valid_us=us(at), temp_f=70)]
    rid = receipt(
        state, "r", "weather_extract", canonical(points), {"model": "hrrr"}, received=at, issue=at
    )
    with db.connect(state) as conn:
        conn.execute(
            (
                "INSERT INTO weather_points(receipt_id,ba,valid_us,temp_f,kind) "
                "VALUES(?, 'DUK',?,70,'forecast')"
            ),
            (rid, us(at)),
        )
    assert weather_inputs(state, "DUK", calendar("2024-01-01", "UTC"), us(at)) == []


def test_post_cutoff_demand_not_used(state):
    cal = calendar("2024-01-09", "UTC")
    with pytest.raises(ValueError):
        demand_inputs(state, "DUK", cal, us(datetime(2024, 1, 8, 23, 55, tzinfo=UTC)), 1000)


def test_no_nearest_lag_or_future_source():
    frame = pd.DataFrame({"timestamp": pd.date_range("2024-01-09", periods=24, freq="h", tz="UTC")})
    raw = pd.Series([999], index=pd.DatetimeIndex(["2024-01-02T00:30Z"]))
    out = align_lags(frame, raw, "UTC", 1000)
    assert out.demand_lag_168.isna().all()


def test_spike_excluded_not_repaired():
    assert quality([100, 9971121, None, -1], 100000).tolist() == [True, False, False, False]


def test_weather_derivatives_recomputed():
    out = weather_features(pd.DataFrame({"a": [1, 2]}), [60, 70])
    assert out.hdh_fcst.tolist() == [5, 0] and out.cdh_fcst.tolist() == [0, 5]


def test_loss_is_proxy_and_directional():
    assert loss(np.array([100, 100]), np.array([90, 110])).tolist() == [50, 10]


def test_temperature_simulation_is_blocked_before_array_access():
    # Passing an object that cannot become an array proves the approval check
    # runs first. No synthetic attack or perturbation is constructed.
    with pytest.raises(PermissionError, match="disabled"):
        temperature_attack(object(), object(), "persistent_neg2")


def test_empty_overlap_unknown_not_green():
    assert disagreement([], [], 24)["status"] == "Unknown"
    assert disagreement([(1, 70)], [(1, 74)], 24)["matched_hours"] == 1


def test_envelope_and_hedge_are_explicit():
    bank = candidates(np.array([100, 110]), np.array([90, 120]), np.array([105, 100]))
    assert bank["Hedge"].tolist() == [97.5, 110]
    assert bank["Robust-envelope"].tolist() == [105, 120]


def test_error_never_contains_url_or_key():
    import requests

    from safegrid.monitor.core import clean_error

    result = clean_error(requests.HTTPError("https://example.org/?api_key=SECRET"))
    assert "SECRET" not in result and "https" not in result


def test_dashboard_without_database(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import safegrid.monitor.config as config

    monkeypatch.setattr(config, "STATE", tmp_path)
    app = AppTest.from_file(str(config.ROOT / "safegrid/monitor/app.py")).run(timeout=30)
    assert not app.exception


def test_dashboard_empty_schema(state, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import safegrid.monitor.config as config

    monkeypatch.setattr(config, "STATE", state)
    app = AppTest.from_file(str(config.ROOT / "safegrid/monitor/app.py")).run(timeout=30)
    assert not app.exception


def test_real_timestamp_imprint_nonce_and_fractional_time():
    from pathlib import Path

    from safegrid.monitor.rfc3161 import inspect_response

    folder = Path(__file__).parent / "fixtures/monitor_v2"
    req = (folder / "public_request.tsq").read_bytes()
    resp = (folder / "public_response.tsr").read_bytes()
    info = inspect_response(req, resp)
    assert info["gen_us"] > 0 and info["upper_us"] is None
    request = tsp.TimeStampReq.load(req)
    request["nonce"] = int(request["nonce"].native) + 1
    with pytest.raises(ValueError, match="nonce"):
        inspect_response(request.dump(), resp)
    with pytest.raises(ValueError, match="imprint"):
        inspect_response(build_timestamp_req("00" * 32), resp)
    altered = tsp.TimeStampResp.load(resp)
    encap = altered["time_stamp_token"]["content"]["encap_content_info"]
    tst = encap["content"].parsed
    tst["gen_time"] = datetime(2026, 12, 5, 12, 0, 0, 123456, tzinfo=UTC)
    encap["content"] = tst
    # A parser can read fractions; this altered token still fails its signature.
    assert inspect_response(req, altered.dump())["gen_us"] % 1_000_000 == 123456


def test_signature_tamper_rejected(tmp_path):
    from pathlib import Path

    folder = Path(__file__).parent / "fixtures/monitor_v2"
    req = (folder / "public_request.tsq").read_bytes()
    resp = tsp.TimeStampResp.load((folder / "public_response.tsr").read_bytes())
    signer = resp["time_stamp_token"]["content"]["signer_infos"][0]
    sig = bytearray(signer["signature"].native)
    sig[-1] ^= 1
    signer["signature"] = bytes(sig)
    result = verify(req, resp.dump(), work=tmp_path)
    # Unavailable verifier may only report Unknown, never Passed.
    assert result["status"] in ("Failed", "Unknown")


def test_public_export_excludes_private_key_and_raw_body(state, tmp_path):
    import zipfile

    from safegrid.monitor.evidence import export_public

    receipt(state, "r", "eia930", b"API-KEY-SECRET", {}, private=True)
    path = tmp_path / "public.zip"
    export_public(state, path)
    with zipfile.ZipFile(path) as archive:
        assert not any("private" in name for name in archive.namelist())
        assert not any(b"API-KEY-SECRET" in archive.read(name) for name in archive.namelist())


@pytest.fixture
def ready_forecast(state, monkeypatch):
    import safegrid.monitor.forecast as forecast

    class Model:
        def predict(self, x):
            return np.full(len(x), 1.0)

    item = dict(upper=1000, scale=100, weather=Model(), none=Model())
    artifact = {"bas": {"DUK": item}, "selector": None}
    monkeypatch.setattr(forecast, "load_bundle", lambda _: (artifact, {"bundle_sha256": "ab" * 32}))
    monkeypatch.setattr(forecast, "weather_inputs", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        forecast,
        "input_proofs",
        lambda *args: [{"integrity": "Passed", "independent_deadline": "Unknown"}],
    )
    before = datetime(2024, 1, 8, 23, 40, tzinfo=UTC)
    monkeypatch.setattr(forecast, "metadata", lambda: {"DUK": {"timezone": "UTC"}})
    raw = [
        {
            "respondent": "DUK",
            "type": "D",
            "period": (stamp + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H"),
            "value": 100,
        }
        for stamp in calendar("2024-01-02", "UTC")
    ]
    rid = receipt(state, "r", "eia930", canonical({"response": {"data": raw}}), {}, received=before)
    with db.connect(state) as conn:
        conn.executemany(
            (
                "INSERT INTO "
                "eia_observations(receipt_id,ba,valid_us,value,provider_type) "
                "VALUES(?,?,?,?,?)"
            ),
            [(rid, "DUK", us(eia_period(row["period"])), row["value"], "D") for row in raw],
        )

    def fake_anchor(state, sha, path):
        return dict(
            id=__import__("uuid").uuid4().hex,
            manifest_sha=sha,
            manifest_path=path,
            status="Passed",
            gen_us=us(before),
            upper_us=None,
            completed_us=us(before),
            request_path=None,
            response_path=None,
            trust_sha=None,
            detail="TEST ONLY",
        )

    monkeypatch.setattr(forecast, "anchor", fake_anchor)
    return forecast


def test_late_start_never_sealed(state, ready_forecast):
    with pytest.raises(ValueError, match="Deadline"):
        ready_forecast.run_forecast(
            state,
            "DUK",
            "2024-01-09",
            preview=False,
            clock=lambda: datetime(2024, 1, 8, 23, 56, tzinfo=UTC),
        )
    assert db.query(state, "SELECT * FROM forecast_runs") == []


def test_crossing_deadline_records_actual_completion(state, ready_forecast):
    moments = iter(
        [
            datetime(2024, 1, 8, 23, 54, tzinfo=UTC),
            datetime(2024, 1, 8, 23, 56, tzinfo=UTC),
            datetime(2024, 1, 8, 23, 57, tzinfo=UTC),
        ]
    )
    result = ready_forecast.run_forecast(
        state, "DUK", "2024-01-09", preview=False, clock=lambda: next(moments)
    )
    assert result["status"] == "Late"
    row = db.query(state, "SELECT * FROM forecast_runs")[0]
    assert row["completed_us"] > row["cutoff_us"]


def test_one_official_forecast_cannot_be_overwritten(state, ready_forecast):
    def clock():
        return datetime(2024, 1, 8, 23, 50, tzinfo=UTC)

    result = ready_forecast.run_forecast(state, "DUK", "2024-01-09", preview=False, clock=clock)
    assert result["status"] == "Sealed"
    with pytest.raises(sqlite3.IntegrityError):
        ready_forecast.run_forecast(state, "DUK", "2024-01-09", preview=False, clock=clock)
    assert len(db.query(state, "SELECT * FROM forecast_runs")) == 1


def test_prediction_values_in_sealed_manifest(state, ready_forecast):
    result = ready_forecast.run_forecast(
        state, "DUK", "2024-01-09", clock=lambda: datetime(2024, 1, 8, 23, 50, tzinfo=UTC)
    )
    import json

    row = db.query(state, "SELECT * FROM forecast_runs WHERE id=?", (result["id"],))[0]
    manifest = json.loads(read_object(state, row["manifest_sha"], row["manifest_path"]))
    assert len(manifest["output"]) == 48  # no-weather and its identical envelope
    assert manifest["output"][0]["prediction_mw"] == 100
    assert manifest["demand_observations"] and manifest["fallback"]


def test_future_demand_and_postcutoff_revisions_do_not_change_lags(state, ready_forecast):
    at = datetime(2024, 1, 8, 23, 50, tzinfo=UTC)
    cal = calendar("2024-01-09", "UTC")
    cols, _, _ = demand_inputs(state, "DUK", cal, us(at), 1000)
    future = receipt(state, "r2", "eia930", b"{}", {}, received=at + pd.Timedelta(hours=1))
    with db.connect(state) as conn:
        conn.execute(
            (
                "INSERT INTO "
                "eia_observations(receipt_id,ba,valid_us,value,provider_type) "
                "VALUES(?,?,?,?,?)"
            ),
            (future, "DUK", us(cal[0].to_pydatetime() - pd.Timedelta(hours=168)), 900, "D"),
        )
    after, _, _ = demand_inputs(state, "DUK", cal, us(at), 1000)
    assert cols == after


def test_scoring_waits_for_actual_day_and_label_maturity(state, ready_forecast):
    result = ready_forecast.run_forecast(
        state, "DUK", "2024-01-09", clock=lambda: datetime(2024, 1, 8, 23, 50, tzinfo=UTC)
    )
    with pytest.raises(ValueError, match="maturity"):
        ready_forecast.score(state, result["id"], maturity=72, at=datetime(2024, 1, 10, tzinfo=UTC))


def test_partial_score_explicit_no_ranking(state, ready_forecast):
    result = ready_forecast.run_forecast(
        state, "DUK", "2024-01-09", clock=lambda: datetime(2024, 1, 8, 23, 50, tzinfo=UTC)
    )
    received = datetime(2024, 1, 10, tzinfo=UTC)
    rid = receipt(state, "labels", "eia930", b"{}", {}, received=received)
    with db.connect(state) as conn:
        conn.execute(
            (
                "INSERT INTO "
                "eia_observations(receipt_id,ba,valid_us,value,provider_type) "
                "VALUES(?,?,?,?,?)"
            ),
            (rid, "DUK", us(datetime(2024, 1, 9, tzinfo=UTC)), 90, "D"),
        )
    summary = ready_forecast.score(
        state, result["id"], maturity=72, at=datetime(2024, 1, 15, tzinfo=UTC)
    )
    assert summary["matched_hours"] == 1 and summary["expected_hours"] == 24
    assert summary["status"].startswith("Partial")


def test_one_ba_beyond_f48_does_not_block_other_ba(state, monkeypatch):
    import safegrid.monitor.collector as collector

    monkeypatch.setattr(collector, "now", lambda: datetime(2024, 1, 2, 5, 10, tzinfo=UTC))
    monkeypatch.setattr(
        collector,
        "fetch_weather_step",
        lambda s, r, source, issue, lead, meta: ({ba: 70 for ba in meta}, []),
    )
    result = collector.collect_weather(
        state,
        "r",
        {"EAST": {"timezone": "America/New_York"}, "WEST": {"timezone": "America/Los_Angeles"}},
        "hrrr",
    )
    assert result["complete_cycles_by_ba"]["WEST"] == 2
    assert "EAST" in result["missing_bas"]


def test_eia_one_ba_failure_does_not_skip_remaining_bas(state, monkeypatch):
    import safegrid.monitor.collector as collector

    monkeypatch.setattr(collector, "api_key", lambda: "TEST_ONLY")
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)

    def fake_fetch(state, run, source, url, **kwargs):
        ba = kwargs["params"]["facets[respondent][]"]
        if ba == "BAD":
            raise ValueError("test malformed provider response")
        raw = canonical(
            {
                "response": {
                    "data": [
                        {"respondent": ba, "type": "D", "period": "2024-01-01T01", "value": 100}
                    ]
                }
            }
        )
        return raw, receipt(state, run, source, raw, {})

    monkeypatch.setattr(collector, "fetch", fake_fetch)
    result = collector.collect_eia(state, "r", {"BAD": {}, "GOOD": {}})
    assert result["coverage"]["GOOD"]["rows"] == 1
    assert set(result["missing_bas"]) == {"BAD", "GOOD"}


def test_tsa_after_deadline_not_on_time_even_if_local_clock_early(
    state, ready_forecast, monkeypatch
):
    old = ready_forecast.anchor

    def late_anchor(state, sha, path):
        result = old(state, sha, path)
        result["gen_us"] = us(datetime(2024, 1, 9, 0, 1, tzinfo=UTC))
        return result

    monkeypatch.setattr(ready_forecast, "anchor", late_anchor)
    result = ready_forecast.run_forecast(
        state,
        "DUK",
        "2024-01-09",
        preview=False,
        clock=lambda: datetime(2024, 1, 8, 23, 50, tzinfo=UTC),
    )
    assert result["status"] == "Late"


def test_real_pinned_timestamp_signature(tmp_path):
    from pathlib import Path

    folder = Path(__file__).parent / "fixtures/monitor_v2"
    result = verify(
        (folder / "public_request.tsq").read_bytes(),
        (folder / "public_response.tsr").read_bytes(),
        work=tmp_path,
    )
    if result["status"] == "Unknown":
        pytest.skip("OpenSSL cannot run in this execution environment")
    assert result["status"] == "Passed"


def test_long_status_rejection_never_reclassified_as_granted(tmp_path):
    status = tsp.PKIStatusInfo(
        {
            "status": "rejection",
            "status_string": ["0\x03\x02\x01\x00" + "A" * 140 + "20261205120000Z"],
        }
    ).dump()
    # RFC permits no token on rejection. Construct the outer sequence because
    # asn1crypto 1.5.1's builder marks that field mandatory.
    raw = b"\x30\x81" + bytes([len(status)]) + status
    assert verify(build_timestamp_req("00" * 32), raw, work=tmp_path)["status"] == "Failed"


def test_consistent_backup_closes_database_and_restores(state, tmp_path):
    import zipfile

    from safegrid.monitor.evidence import backup

    path = tmp_path / "backup.zip"
    db.event(state, "r", "test", "ok")
    result = backup(state, path)
    assert result["sha256"]
    restored = tmp_path / "restored"
    with zipfile.ZipFile(path) as archive:
        archive.extractall(restored)
    assert db.query(restored, "SELECT status FROM events")[0]["status"] == "ok"


def test_insert_or_replace_cannot_bypass_append_only_guards(state):
    rid = receipt(state, "r", "test", b"preserved", {})
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect(state) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO receipts SELECT * FROM receipts WHERE id=?", (rid,)
            )
    assert len(db.query(state, "SELECT id FROM receipts")) == 1


def test_unknown_timestamp_is_visible_collection_failure(state, monkeypatch):
    import safegrid.monitor.collector as collector

    monkeypatch.setattr(collector, "metadata", lambda: {})
    monkeypatch.setattr(collector, "anchor_receipts", lambda *args: {"status": "Unknown"})
    result = collector.run_once(state, sources=())
    assert result["failed_sources"] == ["timestamp"]
    assert (
        db.query(state, "SELECT status FROM events ORDER BY id DESC LIMIT 1")[0]["status"]
        == "partial"
    )


def test_partial_s3_upload_does_not_abort_ready_bas(state, monkeypatch):
    import requests
    import safegrid.monitor.collector as collector

    # At 13:24 UTC on Jan 2, 12Z requires up to f40 for EAST and up to f43 for WEST.
    monkeypatch.setattr(collector, "now", lambda: datetime(2024, 1, 2, 13, 24, tzinfo=UTC))

    def partial_s3(s, r, source, issue, lead, meta):
        if issue.hour == 12 and lead > 40:
            resp = requests.Response()
            resp.status_code = 404
            raise requests.HTTPError(response=resp)
        return ({ba: 68.0 for ba in meta}, [])

    monkeypatch.setattr(collector, "fetch_weather_step", partial_s3)
    result = collector.collect_weather(
        state,
        "r",
        {"EAST": {"timezone": "America/New_York"}, "WEST": {"timezone": "America/Los_Angeles"}},
        "hrrr",
    )
    # EAST gets both 12Z (<=f40) and 06Z (<=f46); WEST is beyond f48 on 06Z and 404 on 12Z f41..43.
    assert result["complete_cycles_by_ba"]["EAST"] == 2
    assert result["complete_cycles_by_ba"]["WEST"] == 0
    assert result["missing_bas"] == ["WEST"]
    assert result["horizon_limited_bas"] == ["WEST"]


def test_multi_tsa_failover_and_non_https_rejected(state, monkeypatch):
    import requests
    import safegrid.monitor.rfc3161 as tsa_mod

    sha, path = store(state, b"manifest-to-anchor")
    bad = tsa_mod.anchor(state, sha, path, url="http://insecure.example/tsr")
    assert bad["status"] == "Unknown" and "non-HTTPS" in bad["detail"]

    calls = []
    monkeypatch.setattr(tsa_mod.time, "sleep", lambda _: None)

    def fake_post(url, data, headers, timeout):
        calls.append((url, tsp.TimeStampReq.load(data)["nonce"].native))
        resp = requests.Response()
        if len(calls) == 1:
            resp.status_code = 500
            resp._content = b"<html>Error!</html>"
            return resp
        resp.status_code = 200
        resp._content = b"DER"
        return resp

    monkeypatch.setattr(tsa_mod.requests, "post", fake_post)
    monkeypatch.setattr(
        tsa_mod,
        "verify",
        lambda req, raw, work=None: {
            "status": "Passed",
            "gen_us": 100,
            "upper_us": 101,
            "trust_sha": "ab" * 32,
            "detail": "Passed on fallback",
        },
    )
    ok = tsa_mod.anchor(state, sha, path)
    assert ok["status"] == "Passed"
    assert len(calls) == 2 and calls[0][1] != calls[1][1]


def test_catchup_anchor_receipts_binds_unanchored_without_backdating(state, monkeypatch):
    import safegrid.monitor.rfc3161 as tsa_mod
    from safegrid.monitor.forecast import input_proofs

    t1 = datetime(2024, 1, 8, 20, 0, tzinfo=UTC)
    past_deadline = datetime(2024, 1, 8, 23, 55, tzinfo=UTC)
    catchup_time = datetime(2024, 1, 9, 2, 0, tzinfo=UTC)
    future_deadline = datetime(2024, 1, 9, 23, 55, tzinfo=UTC)

    rid1 = receipt(state, "run1", "eia930", b"{}", {}, received=t1)
    # Simulate run1 TSA failure (HTTP 500 -> Unknown)
    monkeypatch.setattr(tsa_mod, "now", lambda: t1)
    monkeypatch.setattr(
        tsa_mod,
        "anchor",
        lambda s, sha, p: {
            "id": "a1",
            "manifest_sha": sha,
            "manifest_path": p,
            "status": "Unknown",
            "gen_us": None,
            "upper_us": None,
            "completed_us": us(t1),
            "request_path": None,
            "response_path": None,
            "trust_sha": None,
            "detail": "HTTPError HTTP 500",
        },
    )
    tsa_mod.anchor_receipts(state, "run1")

    # Later run2 succeeds after past_deadline but before future_deadline
    rid2 = receipt(state, "run2", "eia930", b"{}", {}, received=catchup_time)
    monkeypatch.setattr(tsa_mod, "now", lambda: catchup_time)

    def pass_anchor(s, sha, p):
        return {
            "id": "a2",
            "manifest_sha": sha,
            "manifest_path": p,
            "status": "Passed",
            "gen_us": us(catchup_time),
            "upper_us": us(catchup_time) + 1_000_000,
            "completed_us": us(catchup_time),
            "request_path": None,
            "response_path": None,
            "trust_sha": "cd" * 32,
            "detail": "Passed",
        }

    monkeypatch.setattr(tsa_mod, "anchor", pass_anchor)
    monkeypatch.setattr(
        "safegrid.monitor.evidence.verify_anchor",
        lambda s, row, work=None: {
            "status": "Passed",
            "gen_us": us(catchup_time),
            "upper_us": us(catchup_time) + 1_000_000,
        },
    )
    tsa_mod.anchor_receipts(state, "run2")

    # Past deadline CANNOT use the catch-up anchor (zero backdating)
    past_proof = input_proofs(state, [rid1], us(past_deadline))[0]
    assert past_proof["integrity"] == "Unknown"

    # Upcoming deadline CAN verify both rid1 and rid2
    future_proofs = input_proofs(state, [rid1, rid2], us(future_deadline))
    assert all(p["integrity"] == "Passed" for p in future_proofs)
    assert all(p["independent_deadline"] == "Passed" for p in future_proofs)


def test_token_derived_deadline_and_bounded_preference(tmp_path, monkeypatch):
    from safegrid.monitor import db as monitor_db
    from safegrid.monitor import rfc3161 as tsa_mod
    from safegrid.monitor.collector import receipt
    from safegrid.monitor.core import canonical, store
    from safegrid.monitor.forecast import input_proofs

    state = tmp_path / "state_tok"
    monitor_db.init(state)
    t0 = datetime(2024, 1, 9, 1, 0, tzinfo=UTC)
    deadline = datetime(2024, 1, 9, 2, 0, tzinfo=UTC)
    rid = receipt(state, "r1", "eia930", b"{}", {}, received=t0)
    rec = monitor_db.query(state, "SELECT manifest_sha FROM receipts WHERE id=?", (rid,))[0]
    bsha, bpath = store(state, canonical({"type": "receipt_batch_v2", "members": [{"id": rid, "manifest_sha": rec["manifest_sha"]}]}))

    # Anchor 1: unbounded (upper_us=None), early
    tsa_mod.save_anchor(
        state,
        {
            "id": "a_unbounded",
            "manifest_sha": bsha,
            "manifest_path": bpath,
            "status": "Passed",
            "gen_us": us(t0),
            "upper_us": None,
            "completed_us": us(t0),
            "request_path": None,
            "response_path": None,
            "trust_sha": "ab" * 32,
            "detail": "Passed",
        },
        [rid],
    )
    # Anchor 2: bounded in DB, spoofed to look <= deadline in SQLite, but token says late!
    tsa_mod.save_anchor(
        state,
        {
            "id": "a_spoofed",
            "manifest_sha": bsha,
            "manifest_path": bpath,
            "status": "Passed",
            "gen_us": us(t0),
            "upper_us": us(t0) + 1_000_000,
            "completed_us": us(t0),
            "request_path": None,
            "response_path": None,
            "trust_sha": "ab" * 32,
            "detail": "Passed",
        },
        [rid],
    )

    def fake_verify(s, row, work=None):
        if row["id"] == "a_spoofed":
            return {"status": "Passed", "gen_us": us(deadline) + 5_000_000, "upper_us": us(deadline) + 6_000_000}
        return {"status": "Passed", "gen_us": us(t0), "upper_us": None}

    monkeypatch.setattr("safegrid.monitor.evidence.verify_anchor", fake_verify)
    res = input_proofs(state, [rid], us(deadline))[0]
    assert res["anchor_id"] == "a_unbounded"
    assert res["independent_deadline"] == "Unknown"

    # Now add a genuinely bounded anchor and ensure it is preferred over unbounded
    tsa_mod.save_anchor(
        state,
        {
            "id": "a_bounded",
            "manifest_sha": bsha,
            "manifest_path": bpath,
            "status": "Passed",
            "gen_us": us(t0),
            "upper_us": us(t0) + 1_000_000,
            "completed_us": us(t0) + 2_000_000,
            "request_path": None,
            "response_path": None,
            "trust_sha": "ab" * 32,
            "detail": "Passed",
        },
        [rid],
    )

    def fake_verify2(s, row, work=None):
        if row["id"] == "a_bounded":
            return {"status": "Passed", "gen_us": us(t0), "upper_us": us(t0) + 1_000_000}
        return fake_verify(s, row, work)

    monkeypatch.setattr("safegrid.monitor.evidence.verify_anchor", fake_verify2)
    res2 = input_proofs(state, [rid], us(deadline))[0]
    assert res2["anchor_id"] == "a_bounded"
    assert res2["independent_deadline"] == "Passed"


def test_verify_anchor_writes_zero_files_to_state(tmp_path):
    from safegrid.monitor import db as monitor_db
    from safegrid.monitor.core import canonical, digest, store
    from safegrid.monitor.evidence import verify_anchor
    from safegrid.monitor.rfc3161 import build_timestamp_req

    state = tmp_path / "state_ro"
    monitor_db.init(state)
    msha, mpath = store(state, canonical({"type": "test"}))
    tsq = build_timestamp_req(digest(canonical({"type": "test"})))
    (state / "req.tsq").write_bytes(tsq)
    row = {
        "id": "a1",
        "manifest_sha": msha,
        "manifest_path": mpath,
        "request_path": "req.tsq",
        "response_path": None,
    }
    res = verify_anchor(state, row)
    assert res["status"] == "Unknown"
    assert not (state / "verification_runs").exists()


def test_collect_eia_commits_credential_free_normalized_extract(tmp_path, monkeypatch):
    import json

    from safegrid.monitor import db as monitor_db
    from safegrid.monitor.collector import collect_eia

    state = tmp_path / "state_eia"
    monitor_db.init(state)
    monkeypatch.setattr("safegrid.monitor.collector.api_key", lambda: "SUPER_SECRET_EIA_KEY_123456")

    class FakeResp:
        status_code = 200
        headers = {"Content-Type": "application/json"}
        content = json.dumps(
            {
                "response": {
                    "data": [
                        {"period": "2024-01-09T01", "respondent": "DUK", "type": "D", "value": 12345.0}
                    ]
                }
            }
        ).encode("utf-8")

        def raise_for_status(self):
            return None

    monkeypatch.setattr("safegrid.monitor.collector.requests.get", lambda *a, **k: FakeResp())
    out = collect_eia(state, "run_eia_test", {"DUK": {"timezone": "America/New_York"}})
    assert out["coverage"]["DUK"]["rows"] == 1
    rec = monitor_db.query(state, "SELECT * FROM receipts WHERE source='eia930'")[0]
    meta = json.loads(rec["metadata"])
    assert "normalized_extract_sha256" in meta
    assert "normalized_extract_path" in meta
    extract_bytes = (state / meta["normalized_extract_path"]).read_bytes()
    assert b"SUPER_SECRET_EIA_KEY_123456" not in extract_bytes
