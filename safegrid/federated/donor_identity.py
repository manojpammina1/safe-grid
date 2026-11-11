"""Exact identity of the arrays passed to a donor-model training call."""

import hashlib
import json


def donor_fingerprint(clients) -> str:
    digest = hashlib.sha256()
    for ba, client in clients.items():
        digest.update(json.dumps([ba, client.feature_cols], separators=(",", ":")).encode())
        for name in ["x_train", "y_train", "base_train"]:
            value = getattr(client, name)
            digest.update(json.dumps([name, value.shape, value.dtype.str]).encode())
            digest.update(value.tobytes(order="C"))
    return digest.hexdigest()
