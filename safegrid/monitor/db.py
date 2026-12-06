"""Append-only engineering ledger. File-owner tampering requires external audit."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .core import now, us

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_info(version INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS events(
 id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, at_us INTEGER NOT NULL,
 source TEXT NOT NULL, status TEXT NOT NULL, detail TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS receipts(
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL, source TEXT NOT NULL,
 received_us INTEGER NOT NULL, issue_us INTEGER, payload_sha TEXT NOT NULL,
 payload_path TEXT NOT NULL, manifest_sha TEXT NOT NULL, manifest_path TEXT NOT NULL,
 metadata TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS receipt_asof ON receipts(source, received_us);
CREATE TABLE IF NOT EXISTS anchors(
 id TEXT PRIMARY KEY, manifest_sha TEXT NOT NULL, manifest_path TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('Passed','Failed','Unknown')),
 gen_us INTEGER, upper_us INTEGER, completed_us INTEGER NOT NULL,
 request_path TEXT, response_path TEXT, trust_sha TEXT, detail TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS anchor_members(
 anchor_id TEXT NOT NULL REFERENCES anchors(id), receipt_id TEXT NOT NULL REFERENCES receipts(id),
 PRIMARY KEY(anchor_id, receipt_id));
CREATE TABLE IF NOT EXISTS eia_observations(
 id INTEGER PRIMARY KEY, receipt_id TEXT NOT NULL REFERENCES receipts(id),
 ba TEXT NOT NULL, valid_us INTEGER NOT NULL, value REAL, provider_type TEXT NOT NULL,
 UNIQUE(receipt_id, ba, valid_us, provider_type));
CREATE INDEX IF NOT EXISTS eia_asof ON eia_observations(ba, valid_us);
CREATE TABLE IF NOT EXISTS weather_points(
 id INTEGER PRIMARY KEY, receipt_id TEXT NOT NULL REFERENCES receipts(id),
 ba TEXT NOT NULL, valid_us INTEGER NOT NULL, temp_f REAL NOT NULL,
 kind TEXT NOT NULL CHECK(kind IN ('forecast','observation')),
 UNIQUE(receipt_id, ba, valid_us));
CREATE INDEX IF NOT EXISTS weather_asof ON weather_points(ba, valid_us);
CREATE TABLE IF NOT EXISTS forecast_runs(
 id TEXT PRIMARY KEY, ba TEXT NOT NULL, target TEXT NOT NULL, cutoff_us INTEGER NOT NULL,
 started_us INTEGER NOT NULL, completed_us INTEGER NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('Preview','Sealed','Late','Unsealed')),
 protocol_sha TEXT NOT NULL, bundle_sha TEXT NOT NULL,
 manifest_sha TEXT NOT NULL, manifest_path TEXT NOT NULL,
 anchor_id TEXT REFERENCES anchors(id));
CREATE UNIQUE INDEX IF NOT EXISTS official_once ON forecast_runs(ba,target,protocol_sha)
 WHERE status='Sealed';
CREATE TABLE IF NOT EXISTS forecast_values(
 run_id TEXT NOT NULL REFERENCES forecast_runs(id), policy TEXT NOT NULL,
 valid_us INTEGER NOT NULL, prediction REAL NOT NULL, reason TEXT NOT NULL,
 PRIMARY KEY(run_id,policy,valid_us));
CREATE TABLE IF NOT EXISTS score_runs(
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES forecast_runs(id), asof_us INTEGER NOT NULL,
 maturity_hours INTEGER NOT NULL, matched_hours INTEGER NOT NULL, expected_hours INTEGER NOT NULL,
 manifest_sha TEXT NOT NULL, manifest_path TEXT NOT NULL, summary TEXT NOT NULL);
"""
TABLES = (
    "schema_info",
    "events",
    "receipts",
    "anchors",
    "anchor_members",
    "eia_observations",
    "weather_points",
    "forecast_runs",
    "forecast_values",
    "score_runs",
)


@contextmanager
def connect(state: Path, readonly=False):
    path = Path(state).resolve() / "monitor.sqlite"
    if readonly:
        conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)
        conn.execute("PRAGMA query_only=ON")
    else:
        Path(state).mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA recursive_triggers=ON")
    conn.execute("PRAGMA busy_timeout=3000" if readonly else "PRAGMA busy_timeout=15000")
    try:
        yield conn
        if not readonly:
            conn.commit()
    except BaseException:
        if not readonly:
            conn.rollback()
        raise
    finally:
        conn.close()


def init(state):
    with connect(state) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.executescript(SCHEMA)
        found = conn.execute("SELECT version FROM schema_info").fetchall()
        if found and [r[0] for r in found] != [2]:
            raise RuntimeError(
                "Incompatible schema; original database must not be migrated silently"
            )
        if not found:
            conn.execute("INSERT INTO schema_info VALUES (2)")
        for table in TABLES:
            keys = [r[1] for r in conn.execute(f"PRAGMA table_info({table})") if r[5]]
            collision = " AND ".join(f"{k} IS NEW.{k}" for k in keys)
            conn.execute(
                f"CREATE TRIGGER IF NOT EXISTS {table}_insert_guard "
                f"BEFORE INSERT ON {table} WHEN EXISTS "
                f"(SELECT 1 FROM {table} WHERE {collision}) BEGIN "
                "SELECT RAISE(ABORT,'Append-only duplicate key'); END"
            )
            for operation in ("UPDATE", "DELETE"):
                conn.execute(
                    f"CREATE TRIGGER IF NOT EXISTS {table}_{operation.lower()} "
                    f"BEFORE {operation} ON {table} BEGIN "
                    "SELECT RAISE(ABORT,'Append-only evidence'); END"
                )


def event(state, run, source, status, detail=None):
    with connect(state) as conn:
        conn.execute(
            "INSERT INTO events(run_id,at_us,source,status,detail) VALUES(?,?,?,?,?)",
            (run, us(now()), source, status, json.dumps(detail or {}, sort_keys=True)),
        )


def query(state, sql, args=()):
    with connect(state, readonly=True) as conn:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]
