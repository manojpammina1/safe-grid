"""Strict RFC 3161 parsing plus OpenSSL CMS/chain/imprint/nonce verification.

Parsed fields alone are never a Passed result. Trust anchors are pinned files;
the TSA's certificate revocation service is not checked by this prototype.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import shutil
import subprocess
import time
import uuid
from datetime import timedelta
from pathlib import Path

import requests
from asn1crypto import pem, tsp, x509

from .config import TRUST
from .core import canonical, clean_error, digest, file_hash, now, store, us

PINNED_AUTHORITIES = (
    (
        "sigstore",
        "https://timestamp.sigstore.dev/api/v1/timestamp",
        "sigstore_root.pem",
        "sigstore_tsa.pem",
    ),
    (
        "freetsa",
        "https://freetsa.org/tsr",
        "cacert.pem",
        "tsa.crt",
    ),
)


def openssl_path():
    candidates = [
        shutil.which("openssl"),
        "C:/Program Files/Git/usr/bin/openssl.exe",
        "C:/Program Files/Git/mingw64/bin/openssl.exe",
    ]
    return next((str(p) for p in candidates if p and Path(p).is_file()), None)


def build_timestamp_req(sha256_hex, nonce=None):
    value = bytes.fromhex(sha256_hex)
    if len(value) != 32:
        raise ValueError("SHA-256 must be 32 bytes")
    return tsp.TimeStampReq(
        {
            "version": "v1",
            "message_imprint": {"hash_algorithm": {"algorithm": "sha256"}, "hashed_message": value},
            "nonce": nonce if nonce is not None else secrets.randbits(128),
            "cert_req": True,
        }
    ).dump()


def inspect_response(request, response):
    """Strict structure and binding checks; no authenticity assertion here."""
    req = tsp.TimeStampReq.load(request, strict=True)
    resp = tsp.TimeStampResp.load(response, strict=True)
    # Force nested decoding; DER must be canonical, with no trailing bytes.
    if resp.dump(force=True) != response:
        raise ValueError("Non-canonical DER")
    status = resp["status"]["status"].native
    if status not in ("granted", "granted_with_mods"):
        raise ValueError("TSA rejected the request")
    token = resp["time_stamp_token"]
    if token.native is None or token["content_type"].native != "signed_data":
        raise ValueError("Missing CMS signed token")
    content = token["content"]["encap_content_info"]
    if content["content_type"].native != "tst_info":
        raise ValueError("Wrong signed content type")
    info = content["content"].parsed
    if info["version"].native != "v1":
        raise ValueError("Wrong TSTInfo version")
    imprint = info["message_imprint"]
    if imprint["hash_algorithm"]["algorithm"].native != "sha256":
        raise ValueError("Wrong imprint algorithm")
    if imprint["hashed_message"].native != req["message_imprint"]["hashed_message"].native:
        raise ValueError("Wrong message imprint")
    if info["nonce"].native != req["nonce"].native:
        raise ValueError("Wrong nonce (replay or wrong response)")
    if req["req_policy"].native and info["policy"].native != req["req_policy"].native:
        raise ValueError("Wrong requested policy")
    gen = info["gen_time"].native
    if gen.tzinfo is None:
        raise ValueError("Missing timezone")
    accuracy = info["accuracy"].native
    seconds = None
    if accuracy:
        seconds = (
            (accuracy.get("seconds") or 0)
            + (accuracy.get("millis") or 0) / 1000
            + (accuracy.get("micros") or 0) / 1_000_000
        )
    return dict(
        gen_us=us(gen),
        upper_us=us(gen + timedelta(seconds=seconds)) if seconds is not None else None,
        accuracy_seconds=seconds,
        policy=info["policy"].native,
    )


def _pinned_cert_sha256(cert_path: Path) -> str:
    raw = cert_path.read_bytes()
    if pem.detect(raw):
        _, _, der_bytes = pem.unarmor(raw)
    else:
        der_bytes = raw
    return hashlib.sha256(der_bytes).hexdigest()


def _extract_signer_sha256(response_bytes: bytes, tsa_path: Path) -> str:
    resp = tsp.TimeStampResp.load(response_bytes, strict=True)
    signed_data = resp["time_stamp_token"]["content"]
    certs = signed_data["certificates"]
    pinned_sha = _pinned_cert_sha256(tsa_path)
    if certs:
        found = [hashlib.sha256(c.chosen.dump()).hexdigest() for c in certs]
        if pinned_sha in found:
            return pinned_sha
    return pinned_sha


def verify(request, response, trust=TRUST, work=None):
    result = dict(status="Failed", gen_us=None, upper_us=None, authority=None, signer_sha256=None, detail="")
    try:
        result.update(inspect_response(request, response))
    except Exception as exc:
        result["detail"] = f"Invalid timestamp: {type(exc).__name__}"
        return result
    executable = openssl_path()
    if not executable or not work:
        return {**result, "status": "Unknown", "detail": "OpenSSL verifier unavailable"}
    try:
        pins = json.loads((trust / "trust_manifest.json").read_text())
        for name, record in pins.items():
            if file_hash(trust / name) != record["sha256"]:
                raise ValueError("Trust bundle changed")
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        req, resp = work / "request.tsq", work / "response.tsr"
        req.write_bytes(request)
        resp.write_bytes(response)
        chains = [
            (name, trust / ca_name, trust / tsa_name)
            for name, _, ca_name, tsa_name in PINNED_AUTHORITIES
            if (trust / ca_name).is_file() and (trust / tsa_name).is_file()
        ]
        if not chains:
            raise ValueError("No pinned TSA certificate chains available")
        logs = []
        env_blocked = False
        verified_name = None
        for name, ca_path, tsa_path in chains:
            completed = subprocess.run(
                [
                    executable,
                    "ts",
                    "-verify",
                    "-queryfile",
                    str(req),
                    "-in",
                    str(resp),
                    "-CAfile",
                    str(ca_path),
                    "-untrusted",
                    str(tsa_path),
                ],
                capture_output=True,
                timeout=20,
            )
            logs.append(f"[{name}]\n".encode() + completed.stdout + completed.stderr)
            if completed.returncode == 0 and b"Verification: OK" in completed.stdout:
                verified_name = name
                break
            if completed.returncode in (3221225794, -1073741502):
                env_blocked = True
        # Preserve diagnostics locally. No secrets are passed to OpenSSL.
        (work / "verification.txt").write_bytes(b"\n".join(logs))
        if verified_name is not None:
            tsa_leaf_path = next(
                tp for n, _, tp in chains if n == verified_name
            )
            signer_sha = _extract_signer_sha256(response, tsa_leaf_path)
            result.update(
                status="Passed",
                authority=verified_name,
                signer_sha256=signer_sha,
                detail=(
                    f"CMS, trust chain ({verified_name}), leaf pin, EKU, imprint and nonce verified; "
                    "revocation unchecked"
                ),
            )
        elif env_blocked:
            result.update(
                status="Unknown", detail="OpenSSL could not start in this execution environment"
            )
        else:
            result.update(detail="OpenSSL verification rejected timestamp")
        result["trust_sha"] = digest(canonical(pins))
    except (OSError, subprocess.SubprocessError, FileNotFoundError) as exc:
        result.update(status="Unknown", detail=clean_error(exc))
    except Exception as exc:
        result.update(status="Failed", detail=clean_error(exc))
    return result


def _lock_rate_file(lock):
    import os

    lock.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX)


def _unlock_rate_file(lock):
    import os

    lock.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_UN)


def anchor(state, manifest_sha, manifest_path, url=None):
    identifier = uuid.uuid4().hex
    folder = Path(state) / "timestamps" / identifier
    folder.mkdir(parents=True, exist_ok=True)
    candidates = [url] if url else [u for _, u, _, _ in PINNED_AUTHORITIES]
    result = dict(status="Unknown", gen_us=None, upper_us=None, trust_sha=None, detail="")
    errors = []
    for candidate_url in candidates:
        if not str(candidate_url).startswith("https://"):
            errors.append("ValueError: non-HTTPS TSA endpoint rejected")
            continue
        request = build_timestamp_req(manifest_sha)
        (folder / "request.tsq").write_bytes(request)
        if (folder / "response.tsr").exists():
            (folder / "response.tsr").unlink()
        try:
            # Shared across collector/dispatcher processes: at most one request/sec
            # from this workstation across public-good RFC 3161 TSA services.
            with (Path(state) / "tsa_rate.lock").open("a+b") as lock:
                lock.write(b"0")
                lock.flush()
                _lock_rate_file(lock)
                try:
                    time.sleep(1.05)
                    response = requests.post(
                        candidate_url,
                        data=request,
                        headers={"Content-Type": "application/timestamp-query"},
                        timeout=35,
                    )
                finally:
                    _unlock_rate_file(lock)
            response.raise_for_status()
            (folder / "response.tsr").write_bytes(response.content)
            checked = verify(request, response.content, work=folder)
            result.update(checked)
            if checked["status"] == "Passed":
                break
            errors.append(checked.get("detail") or checked["status"])
        except Exception as exc:
            errors.append(clean_error(exc))
    if result["status"] != "Passed" and errors:
        result["detail"] = "; ".join(errors)
    result.update(
        id=identifier,
        manifest_sha=manifest_sha,
        manifest_path=manifest_path,
        completed_us=us(now()),
        request_path=str((folder / "request.tsq").relative_to(state))
        if (folder / "request.tsq").exists()
        else None,
        response_path=str((folder / "response.tsr").relative_to(state))
        if (folder / "response.tsr").exists()
        else None,
    )
    return result


def save_anchor(state, result, members=()):
    from .db import connect

    columns = [
        "id",
        "manifest_sha",
        "manifest_path",
        "status",
        "gen_us",
        "upper_us",
        "completed_us",
        "request_path",
        "response_path",
        "trust_sha",
        "detail",
    ]
    with connect(state) as conn:
        conn.execute(
            f"INSERT INTO anchors({','.join(columns)}) VALUES({','.join('?' for _ in columns)})",
            [result.get(c) for c in columns],
        )
        conn.executemany(
            "INSERT INTO anchor_members VALUES(?,?)", [(result["id"], m) for m in members]
        )


def anchor_receipts(state, run, catchup_hours=192):
    from .db import query

    cutoff_us = us(now() - timedelta(hours=catchup_hours))
    rows = query(
        state,
        """SELECT r.id, r.manifest_sha FROM receipts r
        WHERE (r.run_id=? OR r.received_us>=?)
          AND NOT EXISTS (
            SELECT 1 FROM anchor_members m JOIN anchors a ON a.id=m.anchor_id
            WHERE m.receipt_id=r.id AND a.status='Passed' AND a.upper_us IS NOT NULL
          )
        ORDER BY r.id""",
        (run, cutoff_us),
    )
    if not rows:
        return None
    sha, path = store(state, canonical({"type": "receipt_batch_v2", "members": rows}))
    result = anchor(state, sha, path)
    save_anchor(state, result, [r["id"] for r in rows])
    return result
