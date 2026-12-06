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


def test_persistent_bias_only_peak_and_both_versions():
    hours = np.arange(24)
    expected = np.full(24, 70.0)
    expected[12:21] -= 3.6
    assert np.allclose(
        temperature_attack(
            np.full(24, 70), "persistent_neg2" if False else hours, "persistent_neg2"
        ),
        expected,
    )
    assert np.allclose(
        temperature_attack(np.full(24, 70), hours, "persistent_neg2", cached=True), expected
    )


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
