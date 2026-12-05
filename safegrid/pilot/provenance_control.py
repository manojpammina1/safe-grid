"""Receiver-receipt replay controls; these do not attest historical NOAA delivery.

Trust assumptions: independent trusted receiver key, clock and durable monotonic
state. A valid producer signature authenticates bytes, never meteorological truth.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def aware(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Timezone-aware time required")
    return stamp


def envelope(
    payload: bytes,
    version: int,
    issued: str,
    producer_key: Ed25519PrivateKey,
    receiver_key: Ed25519PrivateKey,
    received: str,
    stream="weather",
):
    metadata = {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "version": version,
        "issued_utc": issued,
        "stream": stream,
    }
    receipt = {
        "envelope_sha256": hashlib.sha256(canonical(metadata)).hexdigest(),
        "received_utc": received,
    }
    return {
        "metadata": metadata,
        "producer_signature": producer_key.sign(canonical(metadata)).hex(),
        "receipt": receipt,
        "receiver_signature": receiver_key.sign(canonical(receipt)).hex(),
    }


def verify(
    payload,
    record,
    producer_public,
    receiver_public,
    deadline,
    minimum_version,
    expected_stream="weather",
    declared_cached_fallback=False,
):
    """Return a rejection reason or OK. Cached fallback deliberately relaxes freshness.

    minimum_version is pinned trusted state for the *current* role. An old valid
    artifact may be used as a declared cached fallback, never relabeled current.
    """
    try:
        metadata, receipt = record["metadata"], record["receipt"]
        producer_public.verify(bytes.fromhex(record["producer_signature"]), canonical(metadata))
        receiver_public.verify(bytes.fromhex(record["receiver_signature"]), canonical(receipt))
        if hashlib.sha256(payload).hexdigest() != metadata["sha256"]:
            return "payload_hash"
        if hashlib.sha256(canonical(metadata)).hexdigest() != receipt["envelope_sha256"]:
            return "receipt_binding"
        if metadata["stream"] != expected_stream:
            return "wrong_stream"
        issued, received, cutoff = (
            aware(metadata["issued_utc"]),
            aware(receipt["received_utc"]),
            aware(deadline),
        )
        if issued > received:
            return "issued_after_receipt"
        if received > cutoff:
            return "late_receipt"
        if metadata["version"] < minimum_version and not declared_cached_fallback:
            return "rollback_current_role"
        return "OK"
    except (InvalidSignature, ValueError, KeyError, TypeError):
        return "invalid_signature_or_record"


def receipt_experiment(include_public_fixture=False):
    producer, receiver, attacker = (Ed25519PrivateKey.generate() for _ in range(3))
    payload = b'{"temperature_c":10}'
    signed_false = b'{"temperature_c":8}'
    args = dict(
        version=2,
        issued="2026-12-04T12:00:00Z",
        producer_key=producer,
        receiver_key=receiver,
        received="2026-12-04T23:00:00Z",
    )
    current = envelope(payload, **args)
    forged = envelope(payload, **{**args, "receiver_key": attacker})
    old = envelope(payload, **{**args, "version": 1})
    records = [
        ("clean", payload, current, False),
        ("tampered_bytes", signed_false, current, False),
        (
            "compromised_source_signed_false_value",
            signed_false,
            envelope(signed_false, **args),
            False,
        ),
        ("forged_receiver", payload, forged, False),
        ("rollback_current", payload, old, False),
        ("declared_cached_fallback", payload, old, True),
        ("late", payload, envelope(payload, **{**args, "received": "2026-12-05T00:01:00Z"}), False),
    ]
    results = [
        {
            "case": name,
            "result": verify(
                data,
                record,
                producer.public_key(),
                receiver.public_key(),
                "2026-12-05T00:00:00Z",
                2,
                declared_cached_fallback=cached,
            ),
        }
        for name, data, record, cached in records
    ]
    if not include_public_fixture:
        return results
    import base64

    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    return {
        "mode": "synthetic replay; no claim of historical NOAA delivery or signatures",
        "producer_public_key_hex": producer.public_key()
        .public_bytes(Encoding.Raw, PublicFormat.Raw)
        .hex(),
        "receiver_public_key_hex": receiver.public_key()
        .public_bytes(Encoding.Raw, PublicFormat.Raw)
        .hex(),
        "deadline": "2026-12-05T00:00:00Z",
        "minimum_current_version": 2,
        "records": [
            {
                "case": name,
                "payload_base64": base64.b64encode(data).decode(),
                "record": record,
                "declared_cached_fallback": cached,
            }
            for name, data, record, cached in records
        ],
        "results": results,
    }
