"""Canonical bytes, UTC arithmetic, content-addressed evidence and safe diagnostics."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

UTC = timezone.utc


def now():
    return datetime.now(UTC)


def us(value: datetime) -> int:
    if value.tzinfo is None:
        raise ValueError("Naive timestamps are forbidden")
    return round(value.timestamp() * 1_000_000)


def dt(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1_000_000, UTC)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def calendar(target: str, zone: str):
    """UTC instants for every local target-day hour, including both DST folds."""
    import pandas as pd

    day = date.fromisoformat(target)
    start = datetime.combine(day, time(), ZoneInfo(zone))
    end = datetime.combine(day + timedelta(days=1), time(), ZoneInfo(zone))
    return pd.date_range(start.astimezone(UTC), end.astimezone(UTC), freq="h", inclusive="left")


def cutoff(target: str, zone: str):
    previous = date.fromisoformat(target) - timedelta(days=1)
    return datetime.combine(previous, time(23, 55), ZoneInfo(zone)).astimezone(UTC)


def clean_error(exc):
    # Never serialize requests exceptions: their URLs can contain credentials.
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return f"{type(exc).__name__}" + (f" HTTP {code}" if code else "")


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def store(state: Path, raw: bytes, private=False):
    """Hash original bytes. Gzip is a storage encoding, not the hashed content.

    EIA bodies can echo the API query/key. Keep exact bytes encrypted locally;
    the public receipt contains only the plaintext hash and sanitized request.
    """
    sha = digest(raw)
    folder = state / ("private_payloads" if private else "objects") / sha[:2]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (sha + (".fernet" if private else ".gz"))
    if not path.exists():
        data = gzip.compress(raw, mtime=0)
        if private:
            from cryptography.fernet import Fernet

            keyfile = state / "private.key"
            try:
                fd = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(Fernet.generate_key())
            data = Fernet(keyfile.read_bytes()).encrypt(data)
        try:
            with path.open("xb") as handle:
                handle.write(data)
        except FileExistsError:
            pass
    return sha, str(path.relative_to(state))


def read_object(state, sha, relative):
    path = (Path(state) / relative).resolve()
    if not path.is_relative_to(Path(state).resolve()):
        raise ValueError("Object outside evidence store")
    data = path.read_bytes()
    if path.suffix == ".fernet":
        from cryptography.fernet import Fernet

        data = Fernet((Path(state) / "private.key").read_bytes()).decrypt(data)
    raw = gzip.decompress(data)
    if digest(raw) != sha:
        raise ValueError("Evidence object hash mismatch")
    return raw


def safe_key(value):
    return re.sub(r"[^A-Za-z0-9_-]", "_", value)
