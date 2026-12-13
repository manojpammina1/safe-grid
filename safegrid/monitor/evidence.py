"""Independent replay checks and credential-free evidence exports."""

from __future__ import annotations

import json
import tempfile
import uuid
import zipfile
from pathlib import Path

from . import db
from .config import TRUST
from .core import canonical, digest, file_hash, read_object
from .rfc3161 import verify


def verify_anchor(state, row, work=None):
    raw = read_object(state, row["manifest_sha"], row["manifest_path"])
    request = (state / row["request_path"]).read_bytes()
    if not row["response_path"]:
        return {"status": "Unknown", "detail": "No TSA response"}
    response = (state / row["response_path"]).read_bytes()
    from asn1crypto import tsp

    req = tsp.TimeStampReq.load(request, strict=True)
    if req["message_imprint"]["hashed_message"].native.hex() != digest(raw):
        return {"status": "Failed", "detail": "Request does not bind the manifest"}
    if work is not None:
        return verify(request, response, work=Path(work))
    with tempfile.TemporaryDirectory() as tmp_dir:
        return verify(request, response, work=Path(tmp_dir))


def verify_receipt(state, row):
    manifest = json.loads(read_object(state, row["manifest_sha"], row["manifest_path"]))
    for name, column in (
        ("receipt_id", "id"),
        ("payload_sha256", "payload_sha"),
        ("received_us", "received_us"),
        ("issue_us", "issue_us"),
        ("source", "source"),
    ):
        if manifest[name] != row[column]:
            raise ValueError("Receipt ledger differs from captured manifest")
    if manifest["metadata"] != json.loads(row["metadata"]):
        raise ValueError("Receipt metadata differs from captured manifest")
    return read_object(state, row["payload_sha"], row["payload_path"])


def audit(state):
    state = Path(state)
    checks, failures = {}, []
    with db.connect(state, readonly=True) as conn:
        checks["sqlite_integrity"] = conn.execute("PRAGMA integrity_check").fetchone()[0]
        checks["foreign_key_violations"] = len(conn.execute("PRAGMA foreign_key_check").fetchall())
    receipts = db.query(state, "SELECT * FROM receipts")
    anchors = db.query(state, "SELECT * FROM anchors")
    for row in receipts:
        try:
            verify_receipt(state, row)
        except Exception as exc:
            failures.append({"receipt": row["id"], "error": type(exc).__name__})
    proof_counts = {"Passed": 0, "Failed": 0, "Unknown": 0}
    for row in anchors:
        try:
            result = verify_anchor(state, row)
            proof_counts[result["status"]] += 1
            raw = json.loads(read_object(state, row["manifest_sha"], row["manifest_path"]))
            if raw.get("type") == "receipt_batch_v2":
                bound = {r["id"]: r["manifest_sha"] for r in raw["members"]}
                members = db.query(
                    state,
                    "SELECT r.id,r.manifest_sha FROM receipts r "
                    "JOIN anchor_members m ON r.id=m.receipt_id WHERE m.anchor_id=?",
                    (row["id"],),
                )
                if bound != {r["id"]: r["manifest_sha"] for r in members}:
                    failures.append({"anchor": row["id"], "error": "MembershipMismatch"})
        except Exception as exc:
            proof_counts["Failed"] += 1
            failures.append({"anchor": row["id"], "error": type(exc).__name__})
    for run in db.query(state, "SELECT * FROM forecast_runs"):
        manifest = json.loads(read_object(state, run["manifest_sha"], run["manifest_path"]))
        rows = db.query(
            state,
            "SELECT policy,valid_us,prediction AS prediction_mw "
            "FROM forecast_values WHERE run_id=?",
            (run["id"],),
        )

        def key(r):
            return (r["policy"], r["valid_us"])

        if sorted(rows, key=key) != sorted(manifest["output"], key=key):
            failures.append({"run": run["id"], "error": "PredictionManifestMismatch"})
    return dict(
        **checks,
        receipts_verified=len(receipts),
        anchors=proof_counts,
        failures=failures,
        status="Passed"
        if not failures
        and not proof_counts["Failed"]
        and not checks["foreign_key_violations"]
        and checks["sqlite_integrity"] == "ok"
        else "Failed",
        caveat="Unknown timestamp transport/verifier availability is not a Passed timestamp",
    )


def export_public(state, destination):
    """Allow-list export: no private key, EIA raw bodies, API errors or .env."""
    state, destination = Path(state), Path(destination)
    rows = {
        table: db.query(state, f"SELECT * FROM {table}")
        for table in (
            "receipts",
            "anchors",
            "anchor_members",
            "eia_observations",
            "weather_points",
            "forecast_runs",
            "forecast_values",
            "score_runs",
        )
    }
    files = set()
    for row in rows["receipts"]:
        files.add(row["manifest_path"])
        if not row["payload_path"].startswith("private_payloads/") and not row[
            "payload_path"
        ].startswith("private_payloads\\"):
            files.add(row["payload_path"])
    for table in ("anchors", "forecast_runs", "score_runs"):
        for row in rows[table]:
            files.add(row["manifest_path"])
    for row in rows["anchors"]:
        files.update(p for p in (row["request_path"], row["response_path"]) if p)
    manifest = dict(
        format="SAFE-GRID public engineering evidence v2",
        ledger=rows,
        excluded=(
            "encrypted original EIA bodies and local decryption key; "
            "normalized EIA observations included"
        ),
        files={str(p): file_hash(state / p) for p in sorted(files)},
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite a previous export.
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", canonical(manifest))
        for path in files:
            archive.write(state / path, path)
        for path in TRUST.iterdir():
            archive.write(path, "trust/" + path.name)
        for path in (state / "models").glob("*"):
            if path.is_file():
                archive.write(path, "models/" + path.name)
        from .config import PROTOCOL, ROOT

        archive.write(PROTOCOL, "code/configs/monitor_v2.json")
        archive.write(ROOT / "safegrid/research_policy.py", "code/safegrid/research_policy.py")
        archive.write(ROOT / "AGENTS.md", "code/AGENTS.md")
        for path in (ROOT / "safegrid/monitor").glob("*.py"):
            archive.write(path, "code/safegrid/monitor/" + path.name)
    return dict(
        path=str(destination), sha256=file_hash(destination), bytes=destination.stat().st_size
    )


def backup(state, destination):
    """Consistent SQLite snapshot plus immutable objects. This backup is private."""
    import sqlite3
    import tempfile
    from contextlib import closing

    state, destination = Path(state), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="safegrid_backup_") as temporary:
        snapshot = Path(temporary) / "monitor.sqlite"
        with (
            db.connect(state, readonly=True) as source,
            closing(sqlite3.connect(snapshot)) as target,
        ):
            source.backup(target)
            target.commit()
        paths = [
            p
            for p in state.rglob("*")
            if p.is_file()
            and not p.name.startswith("monitor.sqlite")
            and p.suffix != ".lock"
            and p.resolve() != destination.resolve()
        ]
        with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as archive:
            archive.write(snapshot, "monitor.sqlite")
            for path in paths:
                archive.write(path, str(path.relative_to(state)))
        return dict(
            path=str(destination),
            sha256=file_hash(destination),
            bytes=destination.stat().st_size,
            warning="PRIVATE backup contains the local decryption key. Do not publish.",
        )
